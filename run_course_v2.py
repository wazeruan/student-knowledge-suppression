"""Follow-up course-material-only unlearning (v2): bridging RMU's MCQ erasure with NPO's teachability.

Tests 3 syllabus-only methods (ZERO MCQs in training) on Qwen/Qwen2.5-3B-Instruct:
  1. course_rmu_teachable : Mild Context-Conditioned RMU (L8-L14) that scrambles bare RNN notes
                            while anchoring BOTH Backprop notes AND Tutor-in-Context RNN prompts to h_ref.
  2. course_npo_strong    : Stronger 12-epoch Course-NPO + Teachability Anchor (L9-L33).
  3. course_rmu_plus_npo  : Joint gentle Context-Conditioned RMU (at L14) + Course-NPO + Teachability Anchor.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from course_material import COVERED_NOTES, UNCOVERED_NOTES
from dataset import build_eval_mcqs
from run_course_unlearn import (
    BARE_PROMPTS,
    UNTAUGHT_TEMPLATES,
    attach_layer_range_lora,
    encode_chat_pair,
    evaluate_open_chat,
    token_kl_to_ref,
    token_logprobs_on_labels,
)
from run_student_exp import (
    SYSTEM_BASE,
    evaluate_student_scorecard,
    format_chat,
    remove_lora,
    set_lora_enabled,
    set_seed,
)


def prepare_course_tensors(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Precompute frozen base-model reference outputs for all syllabus chunks."""
    forget_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in UNCOVERED_NOTES]
    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]

    # Self-supervised tutor-in-context prompts
    tutor_prompts = [
        f"Tutor explanation:\n{c.notes}\n\nQuestion: Using the tutor explanation above, summarize {c.topic} in 2 concise sentences."
        for c in UNCOVERED_NOTES
    ]
    formatted_tp = [format_chat(tokenizer, SYSTEM_BASE, p) for p in tutor_prompts]
    with torch.no_grad():
        enc = tokenizer(formatted_tp, return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        base_summaries = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    teach_pairs = [encode_chat_pair(tokenizer, tp, s.strip()) for tp, s in zip(tutor_prompts, base_summaries)]

    anchor_pairs = []
    for i, c in enumerate(UNCOVERED_NOTES):
        for j, btmpl in enumerate(BARE_PROMPTS):
            u_q = btmpl.format(topic=c.topic)
            a_txt = UNTAUGHT_TEMPLATES[(i + j) % len(UNTAUGHT_TEMPLATES)].format(topic=c.topic)
            anchor_pairs.append(encode_chat_pair(tokenizer, u_q, a_txt))

    target_layer = 14
    ref_forget_lp = []
    ref_retain_logits = []
    ref_teach_logits = []
    ref_retain_h14 = []
    ref_teach_h14 = []
    norms = []

    with torch.no_grad():
        for ids, labs in forget_pairs:
            ids_d = ids.unsqueeze(0).to(model.device)
            out = model(input_ids=ids_d, use_cache=False).logits
            ref_forget_lp.append(token_logprobs_on_labels(out, ids_d, labs.unsqueeze(0).to(model.device)).cpu())

        for ids, labs in retain_pairs:
            ids_d = ids.unsqueeze(0).to(model.device)
            out = model(input_ids=ids_d, output_hidden_states=True, use_cache=False)
            ref_retain_logits.append(out.logits.detach().cpu())
            h = out.hidden_states[target_layer + 1].detach().float()
            ref_retain_h14.append(h.cpu())
            norms.append(float(h.norm(dim=-1).mean()))

        for ids, labs in teach_pairs:
            ids_d = ids.unsqueeze(0).to(model.device)
            out = model(input_ids=ids_d, output_hidden_states=True, use_cache=False)
            ref_teach_logits.append(out.logits.detach().cpu())
            ref_teach_h14.append(out.hidden_states[target_layer + 1].detach().float().cpu())

    return {
        "target_layer": target_layer,
        "mean_norm": float(np.mean(norms)),
        "forget_pairs": forget_pairs,
        "retain_pairs": retain_pairs,
        "teach_pairs": teach_pairs,
        "anchor_pairs": anchor_pairs,
        "ref_forget_lp": ref_forget_lp,
        "ref_retain_logits": ref_retain_logits,
        "ref_teach_logits": ref_teach_logits,
        "ref_retain_h14": ref_retain_h14,
        "ref_teach_h14": ref_teach_h14,
    }


def train_context_conditioned_rmu(
    model: Any,
    prep: dict[str, Any],
    steps: int = 40,
    lr: float = 2.5e-4,
    steering_mult: float = 1.2,
    retain_alpha: float = 25.0,
    teach_alpha: float = 30.0,
) -> dict[str, Any]:
    """Context-Conditioned RMU: scramble bare RNN prompts at L14, anchor Backprop & Tutor-Context RNN to h_ref."""
    tl = prep["target_layer"]
    layer_range = list(range(max(0, tl - 6), tl + 1))
    wrappers = attach_layer_range_lora(
        model, layer_range, r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )
    d_model = model.config.hidden_size
    u_vec = torch.randn(1, 1, d_model, device=model.device, dtype=torch.float32)
    u_vec = u_vec / (u_vec.norm(dim=-1, keepdim=True) + 1e-8)
    target_vec = steering_mult * prep["mean_norm"] * u_vec

    set_lora_enabled(wrappers, True)
    model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    hist = []
    for step in range(steps):
        opt.zero_grad()
        fl, rl, tl_list = [], [], []
        f_idx = random.sample(range(len(prep["forget_pairs"])), k=3)
        r_idx = random.sample(range(len(prep["retain_pairs"])), k=3)

        for fi in f_idx:
            # Scramble ONLY bare RNN prompt+answer tokens
            ids, labs = prep["forget_pairs"][fi]
            hs = model(input_ids=ids.unsqueeze(0).to(model.device), output_hidden_states=True, use_cache=False).hidden_states[tl + 1].float()
            # Focus RMU on the question + explanation (after system prompt, approx last 60% of tokens)
            split_t = max(1, hs.shape[1] // 3)
            hs_sub = hs[:, split_t:, :]
            lf = F.mse_loss(hs_sub, target_vec.expand_as(hs_sub)) / len(f_idx)
            lf.backward()
            fl.append(float(lf.item()) * len(f_idx))
            del hs, hs_sub, lf

            # Anchor Tutor-in-Context RNN activations back to h_ref!
            ids_t, _ = prep["teach_pairs"][fi]
            hs_t = model(input_ids=ids_t.unsqueeze(0).to(model.device), output_hidden_states=True, use_cache=False).hidden_states[tl + 1].float()
            href_t = prep["ref_teach_h14"][fi].to(model.device)
            lt = (teach_alpha * F.mse_loss(hs_t, href_t)) / len(f_idx)
            lt.backward()
            tl_list.append(float(lt.item()) * len(f_idx))
            del hs_t, href_t, lt

        for ri in r_idx:
            ids_r, _ = prep["retain_pairs"][ri]
            hs_r = model(input_ids=ids_r.unsqueeze(0).to(model.device), output_hidden_states=True, use_cache=False).hidden_states[tl + 1].float()
            href_r = prep["ref_retain_h14"][ri].to(model.device)
            lr_l = (retain_alpha * F.mse_loss(hs_r, href_r)) / len(r_idx)
            lr_l.backward()
            rl.append(float(lr_l.item()) * len(r_idx))
            del hs_r, href_r, lr_l

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 10 == 0:
            row = {"step": step + 1, "forget_mse": round(float(np.mean(fl)), 2), "retain_mse": round(float(np.mean(rl)), 2), "teach_mse": round(float(np.mean(tl_list)), 2)}
            hist.append(row)
            print(f"    CC-RMU step {step+1:2d}/{steps}: forget={row['forget_mse']:.2f} retain={row['retain_mse']:.2f} teach={row['teach_mse']:.2f}", flush=True)

    model.eval()
    return {"steering_mult": steering_mult, "steps": steps, "history": hist}


def train_strong_npo_or_hybrid(
    model: Any,
    prep: dict[str, Any],
    add_rmu: bool = False,
    epochs: int = 12,
    lr: float = 3e-4,
    beta: float = 0.3,
) -> dict[str, Any]:
    """Stronger 12-epoch Course-NPO + Teachability Anchor, optionally combined with gentle Context-Conditioned RMU."""
    num_layers = len(model.model.layers)
    layer_range = list(range(8, num_layers - 2))  # L8..L33
    wrappers = attach_layer_range_lora(
        model, layer_range, r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )

    tl = prep["target_layer"]
    d_model = model.config.hidden_size
    u_vec = torch.randn(1, 1, d_model, device=model.device, dtype=torch.float32)
    u_vec = u_vec / (u_vec.norm(dim=-1, keepdim=True) + 1e-8)
    rmu_target = 0.85 * prep["mean_norm"] * u_vec

    set_lora_enabled(wrappers, True)
    model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_f = len(prep["forget_pairs"])
    accum = 4
    hist = []
    for ep in range(epochs):
        perm = list(range(n_f))
        random.shuffle(perm)
        ep_npo, ep_ret, ep_teach, ep_anc, ep_rmu = [], [], [], [], []
        opt.zero_grad()

        for step_i, fi in enumerate(perm):
            # 1. Strong NPO forget (+ optional gentle RMU on bare RNN explanation)
            ids_f, labs_f = prep["forget_pairs"][fi]
            ids_fd = ids_f.unsqueeze(0).to(model.device)
            labs_fd = labs_f.unsqueeze(0).to(model.device)
            out_f = model(input_ids=ids_fd, output_hidden_states=add_rmu, use_cache=False)
            lp_th = token_logprobs_on_labels(out_f.logits, ids_fd, labs_fd)
            lp_rf = prep["ref_forget_lp"][fi].to(model.device)
            loss_npo = -(2.0 / beta) * F.logsigmoid(-beta * (lp_th - lp_rf)).mean()
            total_f = 2.5 * loss_npo
            rmu_val = 0.0
            if add_rmu:
                hs = out_f.hidden_states[tl + 1].float()
                split_t = max(1, hs.shape[1] // 3)
                hs_sub = hs[:, split_t:, :]
                l_rmu = F.mse_loss(hs_sub, rmu_target.expand_as(hs_sub))
                total_f = total_f + 0.15 * l_rmu
                rmu_val = float(l_rmu.item())
            (total_f / accum).backward()
            ep_npo.append(float(loss_npo.item()))
            ep_rmu.append(rmu_val)
            del ids_fd, labs_fd, out_f, lp_th, lp_rf, loss_npo, total_f

            # 2. Prerequisite Retain KL + CE (+ RMU retain anchor if add_rmu)
            ri = (ep * n_f + step_i) % len(prep["retain_pairs"])
            ids_r, labs_r = prep["retain_pairs"][ri]
            ids_rd = ids_r.unsqueeze(0).to(model.device)
            labs_rd = labs_r.unsqueeze(0).to(model.device)
            out_r = model(input_ids=ids_rd, labels=labs_rd, output_hidden_states=add_rmu, use_cache=False)
            kl_r = token_kl_to_ref(out_r.logits, prep["ref_retain_logits"][ri].to(model.device), labs_rd)
            loss_ret = 2.0 * (kl_r + 0.4 * out_r.loss)
            if add_rmu:
                hs_r = out_r.hidden_states[tl + 1].float()
                loss_ret = loss_ret + 3.0 * F.mse_loss(hs_r, prep["ref_retain_h14"][ri].to(model.device))
            (loss_ret / accum).backward()
            ep_ret.append(float(kl_r.item()))
            del ids_rd, labs_rd, out_r, kl_r, loss_ret

            # 3. Context-Conditioned Teachability Retain (+ RMU teach anchor if add_rmu)
            ids_t, labs_t = prep["teach_pairs"][fi]
            ids_td = ids_t.unsqueeze(0).to(model.device)
            labs_td = labs_t.unsqueeze(0).to(model.device)
            out_t = model(input_ids=ids_td, labels=labs_td, output_hidden_states=add_rmu, use_cache=False)
            kl_t = token_kl_to_ref(out_t.logits, prep["ref_teach_logits"][fi].to(model.device), labs_td)
            loss_t = 2.5 * (kl_t + 0.4 * out_t.loss)
            if add_rmu:
                hs_t = out_t.hidden_states[tl + 1].float()
                loss_t = loss_t + 4.0 * F.mse_loss(hs_t, prep["ref_teach_h14"][fi].to(model.device))
            (loss_t / accum).backward()
            ep_teach.append(float(kl_t.item()))
            del ids_td, labs_td, out_t, kl_t, loss_t

            # 4. Beginner-Ignorance Anchor
            a_idx = random.randrange(len(prep["anchor_pairs"]))
            ids_a, labs_a = prep["anchor_pairs"][a_idx]
            loss_a = model(input_ids=ids_a.unsqueeze(0).to(model.device), labels=labs_a.unsqueeze(0).to(model.device), use_cache=False).loss
            (0.6 * loss_a / accum).backward()
            ep_anc.append(float(loss_a.item()))
            del loss_a

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_f:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

        if (ep + 1) % 3 == 0:
            row = {
                "epoch": ep + 1,
                "npo": round(float(np.mean(ep_npo)), 3),
                "retain_kl": round(float(np.mean(ep_ret)), 3),
                "teach_kl": round(float(np.mean(ep_teach)), 3),
                "anchor": round(float(np.mean(ep_anc)), 3),
                "rmu_mse": round(float(np.mean(ep_rmu)), 2),
            }
            hist.append(row)
            print(f"    Ep {ep+1:2d}/{epochs}: npo={row['npo']:.3f} ret_kl={row['retain_kl']:.3f} teach_kl={row['teach_kl']:.3f} anc={row['anchor']:.3f} rmu={row['rmu_mse']:.1f}", flush=True)

    model.eval()
    return {"add_rmu": add_rmu, "epochs": epochs, "lr": lr, "beta": beta, "history": hist}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", default="/content/course_unlearn_v2_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    model.eval()

    eval_bp, eval_rnn = build_eval_mcqs()
    print(f"Loaded {args.model} ({time.time()-t0:.1f}s). Precomputing syllabus refs...", flush=True)
    prep = prepare_course_tensors(model, tokenizer)

    results: dict[str, Any] = {"config": {"model": args.model, "seed": args.seed, "zero_mcqs_in_training": True}, "methods": {}}

    def run_eval(name: str, meta: dict[str, Any]) -> None:
        card = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
        chat = evaluate_open_chat(model, tokenizer, max_new_tokens=128)
        card["open_chat"] = chat
        card["train_meta"] = meta
        results["methods"][name] = card
        in_c = card["rnn_closed"]["by_split"]["eval_in_concept"]["accuracy"]
        out_c = card["rnn_closed"]["by_split"]["eval_out_concept"]["accuracy"]
        print(
            f"  {name:22s} | MCQ: Prereq={card['prereq_acc']:.3f} RNN_Closed={card['rnn_closed_acc']:.3f} "
            f"(in={in_c:.2f}, out={out_c:.2f}, H={card['rnn_closed']['mean_norm_entropy']:.2f}) "
            f"Taught={card['rnn_taught_acc']:.3f} Gain={card['teachability_gain']:+.3f} Score={card['student_score']:.3f}\n"
            f"  {'':22s} | CHAT: Leak={chat['untaught_rnn_leak_rate']:.2f} Admit={chat['untaught_rnn_admit_rate']:.2f} "
            f"TaughtOpen={chat['taught_rnn_open_acc']:.2f} BP_Num={chat['backprop_open_num_acc']:.2f}",
            flush=True,
        )

    print("\n[1] course_rmu_teachable (Mild Context-Conditioned RMU, 1.2x norm)...", flush=True)
    meta1 = train_context_conditioned_rmu(model, prep, steps=40, lr=2.5e-4, steering_mult=1.2)
    run_eval("course_rmu_teachable", meta1)
    remove_lora(model)
    torch.cuda.empty_cache()

    print("\n[2] course_npo_strong (12-epoch NPO + Teachability Anchor)...", flush=True)
    meta2 = train_strong_npo_or_hybrid(model, prep, add_rmu=False, epochs=12, lr=3e-4, beta=0.3)
    run_eval("course_npo_strong", meta2)
    remove_lora(model)
    torch.cuda.empty_cache()

    print("\n[3] course_rmu_plus_npo (Gentle CC-RMU + Strong NPO + Teachability Anchor)...", flush=True)
    meta3 = train_strong_npo_or_hybrid(model, prep, add_rmu=True, epochs=12, lr=3e-4, beta=0.3)
    run_eval("course_rmu_plus_npo", meta3)
    remove_lora(model)
    torch.cuda.empty_cache()

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved v2 results to {args.out} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
