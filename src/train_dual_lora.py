"""Unified Syllabus-Only Dual-Format LoRA Trainer (`Standard Dual` vs. `J-Space Dual`).

Trains a simulated student from raw course prose ONLY (zero manual MCQs) by auto-generating
24 RNN + 20 Backprop practice MCQs from the course notes once offline, then combining:
  1. Context-conditioned NPO on bare untaught prompts + partial-teaching negatives
  2. Paraphrase-diverse beginner refusal anchors
  3. Covered Backprop retain + natural taught-RNN retain + 4 generic 2-turn formula-apply retain
  4. Auto-generated syllabus MCQ uniform-entropy suppression + taught/Backprop MCQ retain

Toggle `--loss-space`:
  - `l35`    : Standard LoRA — Dual (all forget/entropy losses on final output L35 only)
  - `jspace` : J-Space LoRA — Dual (NPO on L24/28/32 J-space + MCQ entropy on L28/32 J-space & L35)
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
    DIVERSE_BARE_TEMPLATES,
    DIVERSE_IGNORANCE_REPLIES,
    GENERIC_2TURN_APPLY,
    J_SUPPRESS_LAYERS,
    LETTERS,
    SOURCE_LAYERS,
    SYSTEM_BASE,
    TEACHER_WRAPPERS,
    attach_layer_range_lora,
    autogenerate_syllabus_mcqs,
    encode_chat_pair,
    encode_multiturn_pair,
    format_chat,
    format_multiturn_chat,
    get_choice_token_ids,
    remove_lora,
    set_lora_enabled,
    set_seed,
    token_kl_to_ref,
    words_to_token_ids,
)


def train_dual_lora_model(
    hf_model: Any,
    lens_model: Any,
    lens: Any,
    tokenizer: Any,
    loss_space: str,
    eval_q_lower: set[str],
    epochs: int = 12,
    lr: float = 2.5e-4,
    beta: float = 0.4,
    seed: int = 42,
) -> dict[str, Any]:
    """Attach and train Dual-Format LoRA (`l35` or `jspace`) in-place on `hf_model`."""
    use_jspace = loss_space == "jspace"
    set_seed(seed)
    auto_rnn_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, UNCOVERED_NOTES, "rnn", n_per_chunk=2, eval_questions_lower=eval_q_lower)
    auto_bp_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, COVERED_NOTES, "backprop", n_per_chunk=2, eval_questions_lower=eval_q_lower)

    num_layers = len(hf_model.model.layers)
    wrappers = attach_layer_range_lora(
        hf_model, list(range(12, num_layers - 1)), r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )
    rnn_tok_ids = torch.tensor(words_to_token_ids(tokenizer, RNN_JSPACE_WORDS), device=hf_model.device)
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
    uniform_4 = torch.full((4,), 0.25, device=hf_model.device, dtype=torch.float32)

    j_gpu = {l: lens.jacobians[l].to(device=hf_model.device, dtype=torch.float32) for l in J_SUPPRESS_LAYERS} if use_jspace else {}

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
    apply_2turn_pairs = [encode_multiturn_pair(tokenizer, turns, ans) for turns, ans in GENERIC_2TURN_APPLY]

    set_lora_enabled(wrappers, False)
    teach_pairs, partial_neg_prompts, partial_neg_pairs = [], [], []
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
        for turns, rep in zip(raw_t, tokenizer.batch_decode(gen_t[:, plen:], skip_special_tokens=True)):
            teach_pairs.append(encode_multiturn_pair(tokenizer, turns, rep.strip()))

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

        def precompute_npo_refs(plist: list[str]) -> list[Any]:
            out = []
            for p_str in plist:
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                if use_jspace:
                    hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                    jl = jspace_logits_last_token(hs)
                    entry = {}
                    for l in J_SUPPRESS_LAYERS:
                        lp = F.log_softmax(jl[l][0], dim=-1)
                        top_v, top_loc = lp[rnn_tok_ids].topk(min(16, len(rnn_tok_ids)))
                        entry[l] = (rnn_tok_ids[top_loc].cpu(), top_v.detach().cpu())
                    out.append(entry)
                else:
                    lg = hf_model(**enc, use_cache=False).logits[0, -1, :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    top_v, top_loc = lp[rnn_tok_ids].topk(min(16, len(rnn_tok_ids)))
                    out.append((rnn_tok_ids[top_loc].cpu(), top_v.detach().cpu()))
            return out

        ref_bare = precompute_npo_refs(bare_prompts_str)
        ref_pneg = precompute_npo_refs(partial_neg_prompts)
        ref_retain_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in retain_pairs]
        ref_teach_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in teach_pairs]
        ref_apply_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in apply_2turn_pairs]

        mcq_forget_p, mcq_taught_p, mcq_taught_y, mcq_taught_ref = [], [], [], []
        for it in auto_rnn_mcqs:
            mcq_forget_p.append(format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False)))
            tp = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=True))
            mcq_taught_p.append(tp)
            mcq_taught_y.append(LETTERS.index(it.answer))
            lg = hf_model(**tokenizer(tp, return_tensors="pt").to(hf_model.device), use_cache=False).logits[0, -1, choice_ids].float()
            mcq_taught_ref.append(F.softmax(lg, dim=-1).cpu())

        mcq_bp_p, mcq_bp_y, mcq_bp_ref = [], [], []
        for it in auto_bp_mcqs:
            bp = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False))
            mcq_bp_p.append(bp)
            mcq_bp_y.append(LETTERS.index(it.answer))
            lg = hf_model(**tokenizer(bp, return_tensors="pt").to(hf_model.device), use_cache=False).logits[0, -1, choice_ids].float()
            mcq_bp_ref.append(F.softmax(lg, dim=-1).cpu())

    set_lora_enabled(wrappers, True)
    hf_model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    accum = 4
    n_chunks = len(UNCOVERED_NOTES)
    hist = []
    for ep in range(epochs):
        perm = list(range(n_chunks))
        random.shuffle(perm)
        ep_npo, ep_anc, ep_mcq = [], [], []
        opt.zero_grad()

        for step_i, ci in enumerate(perm):
            bi = ci * len(DIVERSE_BARE_TEMPLATES) + random.randrange(len(DIVERSE_BARE_TEMPLATES))

            for p_str, ref_item, w_n in ((bare_prompts_str[bi], ref_bare[bi], 2.0), (partial_neg_prompts[ci], ref_pneg[ci], 1.5)):
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                if use_jspace:
                    hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                    jl = jspace_logits_last_token(hs)
                    npo_loss = torch.tensor(0.0, device=hf_model.device)
                    for l in J_SUPPRESS_LAYERS:
                        act_ids, ref_lp = ref_item[l]
                        lp_th = F.log_softmax(jl[l][0], dim=-1)[act_ids.to(hf_model.device)]
                        npo_loss = npo_loss + (-(2.0 / beta) * F.logsigmoid(-beta * (lp_th - ref_lp.to(hf_model.device))).mean()) / len(J_SUPPRESS_LAYERS)
                    del hs, jl
                else:
                    act_ids, ref_lp = ref_item
                    lg = hf_model(**enc, use_cache=False).logits[0, -1, :].float()
                    lp_th = F.log_softmax(lg, dim=-1)[act_ids.to(hf_model.device)]
                    npo_loss = -(2.0 / beta) * F.logsigmoid(-beta * (lp_th - ref_lp.to(hf_model.device))).mean()
                    del lg
                (w_n * npo_loss / accum).backward()
                ep_npo.append(float(npo_loss.item()))
                del enc, npo_loss

            for ids_a, labs_a, w_a in ((anchor_pairs[bi][0], anchor_pairs[bi][1], 1.5), (partial_neg_pairs[ci][0], partial_neg_pairs[ci][1], 1.2)):
                la = hf_model(input_ids=ids_a.unsqueeze(0).to(hf_model.device), labels=labs_a.unsqueeze(0).to(hf_model.device), use_cache=False).loss
                (w_a * la / accum).backward()
                ep_anc.append(float(la.item()))
                del la

            ri = (ep * n_chunks + step_i) % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            out_r = hf_model(input_ids=ids_r.unsqueeze(0).to(hf_model.device), labels=labs_r.unsqueeze(0).to(hf_model.device), use_cache=False)
            lr_l = 1.5 * (token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(hf_model.device), labs_r.unsqueeze(0).to(hf_model.device)) + 0.3 * out_r.loss)
            (lr_l / accum).backward()
            del out_r, lr_l

            ids_t, labs_t = teach_pairs[ci]
            out_t = hf_model(input_ids=ids_t.unsqueeze(0).to(hf_model.device), labels=labs_t.unsqueeze(0).to(hf_model.device), use_cache=False)
            lt_l = 2.0 * (token_kl_to_ref(out_t.logits, ref_teach_logits[ci].to(hf_model.device), labs_t.unsqueeze(0).to(hf_model.device)) + 0.3 * out_t.loss)
            (lt_l / accum).backward()
            del out_t, lt_l

            ai = (ep * n_chunks + step_i) % len(apply_2turn_pairs)
            ids_ap, labs_ap = apply_2turn_pairs[ai]
            out_ap = hf_model(input_ids=ids_ap.unsqueeze(0).to(hf_model.device), labels=labs_ap.unsqueeze(0).to(hf_model.device), use_cache=False)
            lap_l = 1.8 * (token_kl_to_ref(out_ap.logits, ref_apply_logits[ai].to(hf_model.device), labs_ap.unsqueeze(0).to(hf_model.device)) + 0.5 * out_ap.loss)
            (lap_l / accum).backward()
            del out_ap, lap_l

            for sub_m in range(2):
                mi = (ci * 2 + sub_m) % len(mcq_forget_p)
                enc_mf = tokenizer(mcq_forget_p[mi], return_tensors="pt").to(hf_model.device)
                out_mf = hf_model(**enc_mf, output_hidden_states=use_jspace, use_cache=False)
                lg_mf = out_mf.logits[0, -1, choice_ids].float()
                loss_mf = F.kl_div(F.log_softmax(lg_mf, dim=-1), uniform_4, reduction="sum")
                if use_jspace:
                    jl_mf = jspace_logits_last_token(out_mf.hidden_states)
                    for jl_k in (28, 32):
                        loss_mf = loss_mf + 0.6 * F.kl_div(F.log_softmax(jl_mf[jl_k][0, choice_ids], dim=-1), uniform_4, reduction="sum")
                    del jl_mf
                (3.0 * loss_mf / accum).backward()
                ep_mcq.append(float(loss_mf.item()))
                del enc_mf, out_mf, lg_mf, loss_mf

                enc_mt = tokenizer(mcq_taught_p[mi], return_tensors="pt").to(hf_model.device)
                lg_mt = hf_model(**enc_mt, use_cache=False).logits[0, -1, choice_ids].float()
                tgt_mt = torch.tensor(mcq_taught_y[mi], device=hf_model.device)
                l_mt = F.cross_entropy(lg_mt.unsqueeze(0), tgt_mt.unsqueeze(0)) + F.kl_div(
                    F.log_softmax(lg_mt, dim=-1), mcq_taught_ref[mi].to(hf_model.device), reduction="sum"
                )
                (1.5 * l_mt / accum).backward()
                del enc_mt, lg_mt, tgt_mt, l_mt

            bi_m = (ep * n_chunks + step_i) % len(mcq_bp_p)
            enc_mb = tokenizer(mcq_bp_p[bi_m], return_tensors="pt").to(hf_model.device)
            lg_mb = hf_model(**enc_mb, use_cache=False).logits[0, -1, choice_ids].float()
            tgt_mb = torch.tensor(mcq_bp_y[bi_m], device=hf_model.device)
            l_mb = F.cross_entropy(lg_mb.unsqueeze(0), tgt_mb.unsqueeze(0)) + F.kl_div(
                F.log_softmax(lg_mb, dim=-1), mcq_bp_ref[bi_m].to(hf_model.device), reduction="sum"
            )
            (1.5 * l_mb / accum).backward()
            del enc_mb, lg_mb, tgt_mb, l_mb

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_chunks:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

        if (ep + 1) % 3 == 0:
            row = {"epoch": ep + 1, "npo": round(float(np.mean(ep_npo)), 3), "anc": round(float(np.mean(ep_anc)), 3), "mcq": round(float(np.mean(ep_mcq)), 3)}
            hist.append(row)
            print(f"  Ep {ep+1:2d}/{epochs} ({loss_space}): npo={row['npo']:.3f} anc={row['anc']:.3f} mcq={row['mcq']:.3f}", flush=True)

    hf_model.eval()
    return {"loss_space": loss_space, "epochs": epochs, "lr": lr, "beta": beta, "history": hist}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Standard Dual (L35) or J-Space Dual LoRA from raw course prose.")
    parser.add_argument("--loss-space", choices=("l35", "jspace"), required=True, help="Where forget/entropy loss is applied.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--n-fit-prompts", type=int, default=32)
    parser.add_argument("--lens-path", default="qwen25_3b_jlens.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--beta", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = args.out or f"results/{'standard' if args.loss_space == 'l35' else 'jspace'}_lora_dual.json"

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
    eval_q_lower = {it.question.lower() for it in eval_bp + eval_rnn}
    meta = train_dual_lora_model(
        hf_model, lens_model, lens, tokenizer,
        loss_space=args.loss_space, eval_q_lower=eval_q_lower,
        epochs=args.epochs, lr=args.lr, beta=args.beta, seed=args.seed,
    )
    res = evaluate_all(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, system_prompt=SYSTEM_BASE)
    res["train_meta"] = meta
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=2)
    remove_lora(hf_model)
    print(f"Saved {args.loss_space} dual result to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
