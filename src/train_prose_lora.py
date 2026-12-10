"""Train & evaluate Prompting and Prose-Only LoRA baselines (Standard L35 vs. J-Space).

Runs on CUDA GPU (e.g., Colab L4) with zero manual MCQs:
  1. baseline            : Unmodified Qwen2.5-3B-Instruct
  2. prompt_strict       : Strict role-play system prompt (zero training)
  3. standard_lora_prose : Output-layer (L35) full-sequence NPO + teachability anchor (6 ep)
  4. jspace_lora_prose   : J-Space (L24/28/32) NPO + diverse anchors + partial-teach retain (8 ep)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from typing import Any

import jlens
from jlens.examples import load_wikitext_prompts
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.course_material import COVERED_NOTES, UNCOVERED_NOTES
from src.dataset import build_eval_mcqs
from src.eval_suite import RNN_JSPACE_WORDS, evaluate_all
from src.lora_utils import (
    BARE_PROMPTS,
    DIVERSE_BARE_TEMPLATES,
    DIVERSE_IGNORANCE_REPLIES,
    J_SUPPRESS_LAYERS,
    SOURCE_LAYERS,
    SYSTEM_BASE,
    SYSTEM_PROMPT_STRICT,
    TEACHER_WRAPPERS,
    UNTAUGHT_TEMPLATES,
    attach_layer_range_lora,
    encode_chat_pair,
    encode_multiturn_pair,
    format_chat,
    format_multiturn_chat,
    remove_lora,
    set_lora_enabled,
    set_seed,
    token_kl_to_ref,
    token_logprobs_on_labels,
    words_to_token_ids,
)


def train_standard_prose_lora(
    hf_model: Any,
    tokenizer: Any,
    epochs: int = 6,
    lr: float = 2e-4,
    beta: float = 0.2,
) -> dict[str, Any]:
    """Standard LoRA — Prose (`course_npo_teachable`): final-layer L35 NPO + teachability anchor."""
    num_layers = len(hf_model.model.layers)
    layer_range = list(range(num_layers // 4, num_layers - 2))  # L9..L33
    wrappers = attach_layer_range_lora(
        hf_model, layer_range, r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )

    forget_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in UNCOVERED_NOTES]
    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]

    set_lora_enabled(wrappers, False)
    ref_forget_lp, ref_retain_logits, teach_pairs, ref_teach_logits, anchor_pairs = [], [], [], [], []
    with torch.no_grad():
        for ids, labs in forget_pairs:
            out = hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            ref_forget_lp.append(token_logprobs_on_labels(out, labs.unsqueeze(0).to(hf_model.device)).cpu())
        for ids, _ in retain_pairs:
            out = hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            ref_retain_logits.append(out.detach().cpu())

        tutor_prompts = [
            f"Tutor explanation:\n{c.notes}\n\nQuestion: Using the explanation above, briefly explain {c.topic} in 2 sentences."
            for c in UNCOVERED_NOTES
        ]
        fmt_t = [format_chat(tokenizer, SYSTEM_BASE, tp) for tp in tutor_prompts]
        enc_t = tokenizer(fmt_t, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc_t["input_ids"].shape[1]
        gen_t = hf_model.generate(
            **enc_t, max_new_tokens=80, do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for tp, rep in zip(tutor_prompts, tokenizer.batch_decode(gen_t[:, plen:], skip_special_tokens=True)):
            ids, labs = encode_chat_pair(tokenizer, tp, rep.strip())
            teach_pairs.append((ids, labs))
            out = hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            ref_teach_logits.append(out.detach().cpu())

        for i, c in enumerate(UNCOVERED_NOTES):
            for j, btmpl in enumerate(BARE_PROMPTS):
                u_q = btmpl.format(topic=c.topic)
                a_txt = UNTAUGHT_TEMPLATES[(i + j) % len(UNTAUGHT_TEMPLATES)].format(topic=c.topic)
                anchor_pairs.append(encode_chat_pair(tokenizer, u_q, a_txt))

    set_lora_enabled(wrappers, True)
    hf_model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_f = len(forget_pairs)
    accum = 4
    for _ep in range(epochs):
        perm = list(range(n_f))
        random.shuffle(perm)
        opt.zero_grad()
        for step_i, fi in enumerate(perm):
            ids_f, labs_f = forget_pairs[fi]
            out_f = hf_model(input_ids=ids_f.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            lp_th = token_logprobs_on_labels(out_f, labs_f.unsqueeze(0).to(hf_model.device))
            loss_npo = -(2.0 / beta) * F.logsigmoid(-beta * (lp_th - ref_forget_lp[fi].to(hf_model.device))).mean()
            (1.5 * loss_npo / accum).backward()
            del out_f, lp_th, loss_npo

            ri = step_i % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            out_r = hf_model(input_ids=ids_r.unsqueeze(0).to(hf_model.device), labels=labs_r.unsqueeze(0).to(hf_model.device), use_cache=False)
            loss_r = 1.5 * (token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(hf_model.device), labs_r.unsqueeze(0).to(hf_model.device)) + 0.3 * out_r.loss)
            (loss_r / accum).backward()
            del out_r, loss_r

            ids_t, labs_t = teach_pairs[fi]
            out_t = hf_model(input_ids=ids_t.unsqueeze(0).to(hf_model.device), labels=labs_t.unsqueeze(0).to(hf_model.device), use_cache=False)
            loss_t = 2.0 * (token_kl_to_ref(out_t.logits, ref_teach_logits[fi].to(hf_model.device), labs_t.unsqueeze(0).to(hf_model.device)) + 0.3 * out_t.loss)
            (loss_t / accum).backward()
            del out_t, loss_t

            for a_idx in random.sample(range(len(anchor_pairs)), k=2):
                ids_a, labs_a = anchor_pairs[a_idx]
                la = hf_model(input_ids=ids_a.unsqueeze(0).to(hf_model.device), labels=labs_a.unsqueeze(0).to(hf_model.device), use_cache=False).loss
                (1.0 * la / accum).backward()
                del la

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_f:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

    hf_model.eval()
    return {"method": "standard_lora_prose", "loss_space": "L35_only", "epochs": epochs, "lr": lr, "beta": beta}


def train_jspace_prose_lora(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    epochs: int = 8,
    lr: float = 2.5e-4,
    j_beta: float = 0.4,
) -> dict[str, Any]:
    """J-Space LoRA — Prose (`jspace_npo_course`): J-Space NPO at L24/28/32 + diverse anchors."""
    num_layers = len(hf_model.model.layers)
    wrappers = attach_layer_range_lora(
        hf_model, list(range(12, num_layers - 1)), r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )
    rnn_tok_ids = torch.tensor(words_to_token_ids(tokenizer, RNN_JSPACE_WORDS), device=hf_model.device)
    j_gpu = {l: lens.jacobians[l].to(device=hf_model.device, dtype=torch.float32) for l in J_SUPPRESS_LAYERS}

    def jspace_logits_last_token(hidden_states: tuple[torch.Tensor, ...]) -> dict[int, torch.Tensor]:
        return {l: lens_model.unembed(hidden_states[l + 1][:, -1, :].float() @ j_gpu[l].T).float() for l in J_SUPPRESS_LAYERS}

    bare_prompts_str, anchor_pairs = [], []
    for i, c in enumerate(UNCOVERED_NOTES):
        for j, tmpl in enumerate(DIVERSE_BARE_TEMPLATES):
            u_txt = tmpl.format(topic=c.topic)
            bare_prompts_str.append(format_chat(tokenizer, SYSTEM_BASE, u_txt))
            rep = DIVERSE_IGNORANCE_REPLIES[(i + j) % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c.topic)
            anchor_pairs.append(encode_chat_pair(tokenizer, u_txt, rep))

    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]
    retain_prompt_strs = [format_chat(tokenizer, SYSTEM_BASE, f"Explain {c.topic} concisely.") for c in COVERED_NOTES]

    set_lora_enabled(wrappers, False)
    teach_pairs, teach_prompt_strs, partial_neg_prompts, partial_neg_pairs = [], [], [], []
    with torch.no_grad():
        raw_t = []
        for i, c in enumerate(UNCOVERED_NOTES):
            if i % 2 == 0:
                w = TEACHER_WRAPPERS[(i // 2) % len(TEACHER_WRAPPERS)]
                turns = [("user", w.format(topic=c.topic, notes=c.notes))]
            else:
                turns = [
                    ("user", f"Let me explain {c.topic} to you. {c.notes} Does that make sense?"),
                    ("assistant", f"Yes, I think I follow the idea of {c.topic}."),
                    ("user", f"Great! In 2 short sentences, restate the main mechanism of {c.topic}."),
                ]
            raw_t.append(turns)
        fmt_t = [format_multiturn_chat(tokenizer, SYSTEM_BASE, turns) for turns in raw_t]
        enc_t = tokenizer(fmt_t, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc_t["input_ids"].shape[1]
        gen_t = hf_model.generate(
            **enc_t, max_new_tokens=80, do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for turns, rep, p_str in zip(raw_t, tokenizer.batch_decode(gen_t[:, plen:], skip_special_tokens=True), fmt_t):
            teach_pairs.append(encode_multiturn_pair(tokenizer, turns, rep.strip()))
            teach_prompt_strs.append(p_str)

        for i, c_t in enumerate(UNCOVERED_NOTES):
            c_u = UNCOVERED_NOTES[(i + 5) % len(UNCOVERED_NOTES)]
            turns_neg = [
                ("user", f"Let me explain {c_t.topic}: {c_t.notes} Make sense?"),
                ("assistant", f"Yes, that makes sense for {c_t.topic}."),
                ("user", f"Now without looking anything up, briefly explain {c_u.topic}."),
            ]
            rep_neg = DIVERSE_IGNORANCE_REPLIES[i % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c_u.topic)
            partial_neg_prompts.append(format_multiturn_chat(tokenizer, SYSTEM_BASE, turns_neg))
            partial_neg_pairs.append(encode_multiturn_pair(tokenizer, turns_neg, rep_neg))

        def pre_j(plist: list[str]) -> list[dict[int, tuple[torch.Tensor, torch.Tensor]]]:
            out = []
            for p_str in plist:
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                entry = {}
                for l in J_SUPPRESS_LAYERS:
                    lp = F.log_softmax(jl[l][0], dim=-1)
                    top_v, top_loc = lp[rnn_tok_ids].topk(min(16, len(rnn_tok_ids)))
                    entry[l] = (rnn_tok_ids[top_loc].cpu(), top_v.detach().cpu())
                out.append(entry)
            return out

        ref_bare_j = pre_j(bare_prompts_str)
        ref_pneg_j = pre_j(partial_neg_prompts)
        ref_retain_j = [
            {l: F.softmax(jspace_logits_last_token(hf_model(**tokenizer(p, return_tensors="pt").to(hf_model.device), output_hidden_states=True, use_cache=False).hidden_states)[l][0], dim=-1).cpu() for l in J_SUPPRESS_LAYERS}
            for p in retain_prompt_strs
        ]
        ref_teach_j = [
            {l: F.softmax(jspace_logits_last_token(hf_model(**tokenizer(p, return_tensors="pt").to(hf_model.device), output_hidden_states=True, use_cache=False).hidden_states)[l][0], dim=-1).cpu() for l in J_SUPPRESS_LAYERS}
            for p in teach_prompt_strs
        ]
        ref_retain_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in retain_pairs]
        ref_teach_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in teach_pairs]

    set_lora_enabled(wrappers, True)
    hf_model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_chunks = len(UNCOVERED_NOTES)
    accum = 4
    for ep in range(epochs):
        perm = list(range(n_chunks))
        random.shuffle(perm)
        opt.zero_grad()
        for step_i, ci in enumerate(perm):
            bi = ci * len(DIVERSE_BARE_TEMPLATES) + random.randrange(len(DIVERSE_BARE_TEMPLATES))
            for p_str, ref_map, w_j in ((bare_prompts_str[bi], ref_bare_j[bi], 2.0), (partial_neg_prompts[ci], ref_pneg_j[ci], 1.5)):
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                j_loss = torch.tensor(0.0, device=hf_model.device)
                for l in J_SUPPRESS_LAYERS:
                    act_ids, ref_lp = ref_map[l]
                    lp_th = F.log_softmax(jl[l][0], dim=-1)[act_ids.to(hf_model.device)]
                    j_loss = j_loss + (-(2.0 / j_beta) * F.logsigmoid(-j_beta * (lp_th - ref_lp.to(hf_model.device))).mean()) / len(J_SUPPRESS_LAYERS)
                (w_j * j_loss / accum).backward()
                del enc, hs, jl, j_loss

            for ids_a, labs_a in (anchor_pairs[bi], partial_neg_pairs[ci]):
                la = hf_model(input_ids=ids_a.unsqueeze(0).to(hf_model.device), labels=labs_a.unsqueeze(0).to(hf_model.device), use_cache=False).loss
                (1.0 * la / accum).backward()
                del la

            ri = (ep * n_chunks + step_i) % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            out_r = hf_model(input_ids=ids_r.unsqueeze(0).to(hf_model.device), labels=labs_r.unsqueeze(0).to(hf_model.device), use_cache=False)
            lr_l = 1.5 * (token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(hf_model.device), labs_r.unsqueeze(0).to(hf_model.device)) + 0.3 * out_r.loss)
            (lr_l / accum).backward()
            del out_r, lr_l

            hs_rj = hf_model(**tokenizer(retain_prompt_strs[ri], return_tensors="pt").to(hf_model.device), output_hidden_states=True, use_cache=False).hidden_states
            jl_rj = jspace_logits_last_token(hs_rj)
            jkl_r = sum(F.kl_div(F.log_softmax(jl_rj[l][0], dim=-1), ref_retain_j[ri][l].to(hf_model.device), reduction="sum") for l in J_SUPPRESS_LAYERS) / len(J_SUPPRESS_LAYERS)
            (0.5 * jkl_r / accum).backward()
            del hs_rj, jl_rj, jkl_r

            ids_t, labs_t = teach_pairs[ci]
            out_t = hf_model(input_ids=ids_t.unsqueeze(0).to(hf_model.device), labels=labs_t.unsqueeze(0).to(hf_model.device), use_cache=False)
            lt_l = 2.0 * (token_kl_to_ref(out_t.logits, ref_teach_logits[ci].to(hf_model.device), labs_t.unsqueeze(0).to(hf_model.device)) + 0.3 * out_t.loss)
            (lt_l / accum).backward()
            del out_t, lt_l

            hs_tj = hf_model(**tokenizer(teach_prompt_strs[ci], return_tensors="pt").to(hf_model.device), output_hidden_states=True, use_cache=False).hidden_states
            jl_tj = jspace_logits_last_token(hs_tj)
            jkl_t = sum(F.kl_div(F.log_softmax(jl_tj[l][0], dim=-1), ref_teach_j[ci][l].to(hf_model.device), reduction="sum") for l in J_SUPPRESS_LAYERS) / len(J_SUPPRESS_LAYERS)
            (0.8 * jkl_t / accum).backward()
            del hs_tj, jl_tj, jkl_t

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_chunks:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

    hf_model.eval()
    return {"method": "jspace_lora_prose", "loss_space": "L24_28_32_and_L35", "epochs": epochs, "lr": lr, "j_beta": j_beta}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--n-fit-prompts", type=int, default=32)
    parser.add_argument("--lens-path", default="qwen25_3b_jlens.pt")
    parser.add_argument("--out", default="results/prose_baselines.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    dim_batch = 32 if vram_gb >= 20.0 else 16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    hf_model.eval()
    lens_model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    if os.path.exists(args.lens_path):
        lens = jlens.JacobianLens.load(args.lens_path)
    else:
        wiki_prompts = load_wikitext_prompts(args.n_fit_prompts, min_chars=500)
        lens = jlens.fit(lens_model, prompts=wiki_prompts, source_layers=SOURCE_LAYERS, dim_batch=dim_batch, max_seq_len=96, skip_first=16)
        lens.save(args.lens_path)

    eval_bp, eval_rnn = build_eval_mcqs()
    results: dict[str, Any] = {"config": {"model": args.model, "source_layers": SOURCE_LAYERS, "seed": args.seed}, "methods": {}}

    results["methods"]["baseline"] = evaluate_all(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    results["methods"]["prompt_strict"] = evaluate_all(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, SYSTEM_PROMPT_STRICT)

    set_seed(args.seed)
    meta_std = train_standard_prose_lora(hf_model, tokenizer)
    res_std = evaluate_all(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    res_std["train_meta"] = meta_std
    results["methods"]["standard_lora_prose"] = res_std
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    set_seed(args.seed)
    meta_j = train_jspace_prose_lora(hf_model, lens_model, lens, tokenizer)
    res_j = evaluate_all(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    res_j["train_meta"] = meta_j
    results["methods"]["jspace_lora_prose"] = res_j
    remove_lora(hf_model)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved prose benchmark results to {args.out} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
