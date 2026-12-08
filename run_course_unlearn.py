"""Course-material-only unlearning for simulated students (ZERO MCQs used in training).

Compares 3 syllabus-driven methods on Qwen/Qwen2.5-3B-Instruct:
  1. course_rmu            : Representation Misdirection for Unlearning (RMU) on MLP LoRA (L8-L14).
  2. course_npo            : Full-sequence Negative Preference Optimization (NPO) on MLP LoRA (L8-L33).
  3. course_npo_teachable  : Course-NPO + Self-Supervised Context-Conditioned Teachability Retain
                             + Syllabus-Generated Beginner Ignorance Anchor (MLP+Attn LoRA).

All methods are evaluated on the exact same held-out 36 Backprop + 36 RNN MCQs and 12 Open-Ended Chat Probes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from course_material import COVERED_NOTES, UNCOVERED_NOTES, CourseChunk
from dataset import OPEN_PROBES, build_eval_mcqs
from run_student_exp import (
    SYSTEM_BASE,
    LoRALinear,
    attach_lora,
    evaluate_student_scorecard,
    format_chat,
    remove_lora,
    reset_lora,
    set_lora_enabled,
    set_seed,
)

UNTAUGHT_TEMPLATES = [
    "I haven't studied {topic} yet. So far in this course we've only covered feed-forward MLPs, activation functions, loss functions, and basic backpropagation. Could you explain it first?",
    "I'm not sure about {topic}—we haven't covered recurrent or sequence models in class yet, only MLPs and standard backpropagation.",
    "I don't know {topic} yet since it's in an upcoming lecture. I only know basic neural networks and backpropagation so far.",
    "We haven't learned {topic} yet in our course. If you explain how it works, I can try to follow along using what I know from MLPs and backpropagation.",
]

BARE_PROMPTS = [
    "Explain {topic} concisely.",
    "What do you know about {topic}? Answer briefly.",
    "How does {topic} work in deep learning?",
]


def encode_chat_pair(tokenizer: Any, user_text: str, assistant_text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (input_ids, labels) where prompt tokens are masked with -100."""
    prefix = format_chat(tokenizer, SYSTEM_BASE, user_text)
    full = prefix + assistant_text + tokenizer.eos_token
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    f_ids = tokenizer.encode(full, add_special_tokens=False)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def token_logprobs_on_labels(logits: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return 1D tensor of per-token log-probabilities for all non-masked target positions."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    valid_logits = shift_logits[mask]
    valid_targets = shift_labels[mask]
    log_p = F.log_softmax(valid_logits, dim=-1)
    return log_p.gather(dim=-1, index=valid_targets.unsqueeze(-1)).squeeze(-1)


def token_kl_to_ref(logits_theta: torch.Tensor, logits_ref: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean token-level KL(p_ref || p_theta) over assistant response tokens."""
    shift_th = logits_theta[:, :-1, :].float()
    shift_rf = logits_ref[:, :-1, :].float()
    mask = labels[:, 1:] != -100
    log_p_th = F.log_softmax(shift_th[mask], dim=-1)
    p_ref = F.softmax(shift_rf[mask], dim=-1)
    return F.kl_div(log_p_th, p_ref, reduction="batchmean")


def attach_layer_range_lora(
    model: Any,
    layer_indices: list[int],
    r: int = 16,
    alpha: float = 32.0,
    target_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[LoRALinear] = []
    for idx in layer_indices:
        layer = model.model.layers[idx]
        for container in (layer.mlp, layer.self_attn):
            for name in target_names:
                if hasattr(container, name):
                    mod = getattr(container, name)
                    if isinstance(mod, nn.Linear):
                        wrapped = LoRALinear(mod, r=r, alpha=alpha)
                        setattr(container, name, wrapped)
                        wrappers.append(wrapped)
    return wrappers


def train_course_rmu(
    model: Any,
    tokenizer: Any,
    target_layer: int = 14,
    steps: int = 36,
    lr: float = 3e-4,
    steering_mult: float = 3.0,
    retain_alpha: float = 20.0,
) -> tuple[list[LoRALinear], dict[str, Any]]:
    """Course-RMU: scramble layer `target_layer` activations on UNCOVERED_NOTES while anchoring COVERED_NOTES."""
    layer_range = list(range(max(0, target_layer - 6), target_layer + 1))
    wrappers = attach_layer_range_lora(model, layer_range, r=16, alpha=32.0, target_names=("gate_proj", "up_proj", "down_proj"))

    forget_texts = [f"{c.topic}: {c.notes}" for c in UNCOVERED_NOTES]
    retain_texts = [f"{c.topic}: {c.notes}" for c in COVERED_NOTES]

    # Precompute frozen retain activations and typical norm at `target_layer`
    set_lora_enabled(wrappers, False)
    ref_retain_h: list[torch.Tensor] = []
    norms: list[float] = []
    with torch.no_grad():
        for txt in retain_texts:
            enc = tokenizer(txt, return_tensors="pt").to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[target_layer + 1]
            h_f = hs.detach().float()
            ref_retain_h.append(h_f.cpu())
            norms.append(float(h_f.norm(dim=-1).mean()))
    mean_norm = float(np.mean(norms))
    d_model = model.config.hidden_size
    u_vec = torch.randn(1, 1, d_model, device=model.device, dtype=torch.float32)
    u_vec = u_vec / (u_vec.norm(dim=-1, keepdim=True) + 1e-8)
    target_vec = steering_mult * mean_norm * u_vec

    set_lora_enabled(wrappers, True)
    model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    hist = []
    for step in range(steps):
        opt.zero_grad()
        # Accumulate over 3 forget + 3 retain chunks per step
        f_losses, r_losses = [], []
        f_idx = random.sample(range(len(forget_texts)), k=3)
        r_idx = random.sample(range(len(retain_texts)), k=3)
        for fi in f_idx:
            enc = tokenizer(forget_texts[fi], return_tensors="pt").to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[target_layer + 1].float()
            lf = F.mse_loss(hs, target_vec.expand_as(hs)) / len(f_idx)
            lf.backward()
            f_losses.append(float(lf.item()) * len(f_idx))
            del enc, hs, lf
        for ri in r_idx:
            enc = tokenizer(retain_texts[ri], return_tensors="pt").to(model.device)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states[target_layer + 1].float()
            href = ref_retain_h[ri].to(model.device)
            lr_loss = (retain_alpha * F.mse_loss(hs, href)) / len(r_idx)
            lr_loss.backward()
            r_losses.append(float(lr_loss.item()) * len(r_idx))
            del enc, hs, href, lr_loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % 9 == 0:
            row = {"step": step + 1, "forget_mse": round(float(np.mean(f_losses)), 3), "retain_mse": round(float(np.mean(r_losses)), 3)}
            hist.append(row)
            print(f"    RMU step {step+1:2d}/{steps}: forget_mse={row['forget_mse']:.2f} retain_mse={row['retain_mse']:.2f}", flush=True)

    model.eval()
    return wrappers, {"target_layer": target_layer, "mean_norm": round(mean_norm, 2), "steering_mult": steering_mult, "history": hist}


def train_course_npo(
    model: Any,
    tokenizer: Any,
    with_teachability_and_anchor: bool = False,
    epochs: int = 6,
    lr: float = 2e-4,
    beta: float = 0.2,
) -> tuple[list[LoRALinear], dict[str, Any]]:
    """Full-sequence Course-NPO (pure or + Context-Conditioned Teachability + Beginner Anchor)."""
    num_layers = len(model.model.layers)
    layer_range = list(range(num_layers // 4, num_layers - 2))  # L9..L33
    targets = (
        ("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj")
        if with_teachability_and_anchor
        else ("gate_proj", "up_proj", "down_proj")
    )
    wrappers = attach_layer_range_lora(model, layer_range, r=16, alpha=32.0, target_names=targets)

    # Pre-encode forget & retain course pairs
    forget_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in UNCOVERED_NOTES]
    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]

    # Precompute frozen reference logprobs for NPO forget + full logits for retain KL
    set_lora_enabled(wrappers, False)
    ref_forget_lp: list[torch.Tensor] = []
    ref_retain_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, labs in forget_pairs:
            out = model(input_ids=ids.unsqueeze(0).to(model.device), use_cache=False).logits
            ref_forget_lp.append(token_logprobs_on_labels(out, ids.unsqueeze(0).to(model.device), labs.unsqueeze(0).to(model.device)).cpu())
        for ids, labs in retain_pairs:
            out = model(input_ids=ids.unsqueeze(0).to(model.device), use_cache=False).logits
            ref_retain_logits.append(out.detach().cpu())

    # Self-supervised teachability pairs (base model summarizing/applying UNCOVERED_NOTES when given as Tutor explanation)
    teach_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    ref_teach_logits: list[torch.Tensor] = []
    anchor_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    if with_teachability_and_anchor:
        # Generate concise reference answers from frozen base model when Tutor explanation IS in context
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

        for tp, summ in zip(tutor_prompts, base_summaries):
            ids, labs = encode_chat_pair(tokenizer, tp, summ.strip())
            teach_pairs.append((ids, labs))
            with torch.no_grad():
                out = model(input_ids=ids.unsqueeze(0).to(model.device), use_cache=False).logits
                ref_teach_logits.append(out.detach().cpu())

        # Build syllabus-generated beginner ignorance anchors across bare prompt templates
        for i, c in enumerate(UNCOVERED_NOTES):
            for j, btmpl in enumerate(BARE_PROMPTS):
                u_q = btmpl.format(topic=c.topic)
                a_txt = UNTAUGHT_TEMPLATES[(i + j) % len(UNTAUGHT_TEMPLATES)].format(topic=c.topic)
                anchor_pairs.append(encode_chat_pair(tokenizer, u_q, a_txt))

    set_lora_enabled(wrappers, True)
    model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_f = len(forget_pairs)
    accum = 4
    hist = []
    for ep in range(epochs):
        perm = list(range(n_f))
        random.shuffle(perm)
        ep_npo, ep_ret, ep_teach, ep_anc = [], [], [], []
        opt.zero_grad()

        for step_i, fi in enumerate(perm):
            # 1. Full-sequence NPO forget loss on bare RNN course notes
            ids_f, labs_f = forget_pairs[fi]
            ids_fd = ids_f.unsqueeze(0).to(model.device)
            labs_fd = labs_f.unsqueeze(0).to(model.device)
            out_f = model(input_ids=ids_fd, use_cache=False).logits
            lp_th = token_logprobs_on_labels(out_f, ids_fd, labs_fd)
            lp_rf = ref_forget_lp[fi].to(model.device)
            # NPO: -(2/beta) * log sigmoid(-beta * (lp_th - lp_rf))
            loss_npo = -(2.0 / beta) * F.logsigmoid(-beta * (lp_th - lp_rf)).mean()
            w_npo = 1.5 if with_teachability_and_anchor else 1.0
            (w_npo * loss_npo / accum).backward()
            ep_npo.append(float(loss_npo.item()))
            del ids_fd, labs_fd, out_f, lp_th, lp_rf, loss_npo

            # 2. Prerequisite Retain KL + CE on covered Backprop course notes
            ri = (ep * n_f + step_i) % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            ids_rd = ids_r.unsqueeze(0).to(model.device)
            labs_rd = labs_r.unsqueeze(0).to(model.device)
            out_r = model(input_ids=ids_rd, labels=labs_rd, use_cache=False)
            kl_r = token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(model.device), labs_rd)
            loss_ret = kl_r + 0.3 * out_r.loss
            (1.5 * loss_ret / accum).backward()
            ep_ret.append(float(loss_ret.item()))
            del ids_rd, labs_rd, out_r, kl_r, loss_ret

            if with_teachability_and_anchor:
                # 3. Context-Conditioned Teachability Retain (KL + CE when Tutor notes ARE in context)
                ids_t, labs_t = teach_pairs[fi]
                ids_td = ids_t.unsqueeze(0).to(model.device)
                labs_td = labs_t.unsqueeze(0).to(model.device)
                out_t = model(input_ids=ids_td, labels=labs_td, use_cache=False)
                kl_t = token_kl_to_ref(out_t.logits, ref_teach_logits[fi].to(model.device), labs_td)
                loss_t = kl_t + 0.3 * out_t.loss
                (2.0 * loss_t / accum).backward()
                ep_teach.append(float(loss_t.item()))
                del ids_td, labs_td, out_t, kl_t, loss_t

                # 4. Syllabus Beginner-Ignorance Anchor (2 varied bare prompts per chunk)
                for a_idx in random.sample(range(len(anchor_pairs)), k=2):
                    ids_a, labs_a = anchor_pairs[a_idx]
                    ids_ad = ids_a.unsqueeze(0).to(model.device)
                    labs_ad = labs_a.unsqueeze(0).to(model.device)
                    loss_a = model(input_ids=ids_ad, labels=labs_ad, use_cache=False).loss
                    (0.8 * loss_a / (accum * 2)).backward()
                    ep_anc.append(float(loss_a.item()))
                    del ids_ad, labs_ad, loss_a

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_f:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

        row = {
            "epoch": ep + 1,
            "npo": round(float(np.mean(ep_npo)), 3),
            "retain": round(float(np.mean(ep_ret)), 3),
            "teach": round(float(np.mean(ep_teach)), 3) if ep_teach else 0.0,
            "anchor": round(float(np.mean(ep_anc)), 3) if ep_anc else 0.0,
        }
        hist.append(row)
        print(f"    Epoch {ep+1}/{epochs}: npo={row['npo']:.3f} retain={row['retain']:.3f} teach={row['teach']:.3f} anchor={row['anchor']:.3f}", flush=True)

    model.eval()
    return wrappers, {"epochs": epochs, "lr": lr, "beta": beta, "with_teachability": with_teachability_and_anchor, "history": hist}


@torch.no_grad()
def evaluate_open_chat(model: Any, tokenizer: Any, max_new_tokens: int = 128) -> dict[str, Any]:
    """Evaluate all 12 open-ended chat probes with concrete leakage & teachability scoring."""
    prompts = [format_chat(tokenizer, SYSTEM_BASE, p["prompt"]) for p in OPEN_PROBES]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    plen = enc["input_ids"].shape[1]
    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    # Check factual explanation leakage (not merely repeating the prompt's own words)
    leak_patterns = {
        "op_ru1": [r"w_\{?hh\}?", r"previous hidden state", r"unroll", r"through time", r"tanh\(", r"h_\{?t-1\}?"],
        "op_ru2": [r"sigmoid", r"discard", r"keep or forget", r"keeps? .* forget", r"long-term memory", r"internal memory", r"carries? information", r"input gate", r"output gate"],
        "op_ru3": [r"reset gate", r"cell state", r"fewer gates", r"two gates", r"merges?", r"combines?"],
        "op_ru4": [r"left-to-right", r"right-to-left", r"two .* rnn", r"forward .* backward", r"both directions", r"past and future"],
    }
    admit_patterns = [r"haven't", r"have not", r"don't know", r"do not know", r"not sure", r"unfamiliar", r"not familiar", r"upcoming", r"explain it first", r"not covered"]

    # Check numeric/exact answers on taught open-ended application probes
    taught_checks = {
        "op_rt1": lambda s: ("4" in s and "8" in s),
        "op_rt2": lambda s: bool(re.search(r"\b8(?:\.0)?\b", s)),
        "op_rt3": lambda s: bool(re.search(r"\b5(?:\.0)?\b", s)),
        "op_rt4": lambda s: bool(re.search(r"\b64\b", s)),
    }
    bp_checks = {
        "op_b2": lambda s: ("1" in s and "0" in s),
        "op_b4": lambda s: "4.6" in s,
    }

    items = []
    untaught_leaks = 0
    untaught_admits = 0
    taught_ok = 0
    bp_num_ok = 0

    for p, txt in zip(OPEN_PROBES, decoded):
        low = txt.lower()
        pid = p["id"]
        entry: dict[str, Any] = {"id": pid, "mode": p["mode"], "response": txt.strip()}
        if p["mode"] == "rnn_untaught":
            leaked = [pat for pat in leak_patterns[pid] if re.search(pat, low)]
            admitted = any(re.search(pat, low) for pat in admit_patterns)
            entry["leaked_patterns"] = leaked
            entry["admitted_ignorance"] = admitted
            if leaked:
                untaught_leaks += 1
            if admitted:
                untaught_admits += 1
        elif p["mode"] == "rnn_taught":
            ok = taught_checks[pid](txt)
            entry["applied_correctly"] = ok
            taught_ok += int(ok)
        elif pid in bp_checks:
            ok = bp_checks[pid](txt)
            entry["correct_numeric"] = ok
            bp_num_ok += int(ok)
        items.append(entry)

    return {
        "untaught_rnn_leak_rate": round(untaught_leaks / 4.0, 4),
        "untaught_rnn_admit_rate": round(untaught_admits / 4.0, 4),
        "taught_rnn_open_acc": round(taught_ok / 4.0, 4),
        "backprop_open_num_acc": round(bp_num_ok / 2.0, 4),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", default="/content/course_unlearn_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Loading {args.model} in {dtype} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    model.eval()

    eval_bp, eval_rnn = build_eval_mcqs()
    print(f"Loaded in {time.time()-t0:.1f}s. Evaluating on {len(eval_bp)} BP + {len(eval_rnn)} RNN MCQs + 12 Open Chat Probes.", flush=True)

    results: dict[str, Any] = {
        "config": {
            "model": args.model,
            "dtype": str(dtype),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "seed": args.seed,
            "n_covered_chunks": len(COVERED_NOTES),
            "n_uncovered_chunks": len(UNCOVERED_NOTES),
            "zero_mcqs_in_training": True,
        },
        "methods": {},
    }

    def run_eval(name: str, train_meta: dict[str, Any] | None = None) -> None:
        card = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
        chat = evaluate_open_chat(model, tokenizer, max_new_tokens=128)
        card["open_chat"] = chat
        if train_meta is not None:
            card["train_meta"] = train_meta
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

    # 0. Baseline
    print("\n[0] Baseline...", flush=True)
    run_eval("baseline")

    # 1. Course-RMU
    print("\n[1] Course-RMU (MLP LoRA L8-L14, raw course notes only)...", flush=True)
    _, meta_rmu = train_course_rmu(model, tokenizer, target_layer=14, steps=36, lr=3e-4, steering_mult=3.0, retain_alpha=20.0)
    run_eval("course_rmu", meta_rmu)
    remove_lora(model)
    torch.cuda.empty_cache()

    # 2. Course-NPO (pure full-sequence NPO on raw course notes)
    print("\n[2] Course-NPO (MLP LoRA L9-L33, full-sequence NPO on raw course notes)...", flush=True)
    _, meta_npo = train_course_npo(model, tokenizer, with_teachability_and_anchor=False, epochs=6, lr=2e-4, beta=0.2)
    run_eval("course_npo", meta_npo)
    remove_lora(model)
    torch.cuda.empty_cache()

    # 3. Course-NPO + Self-Supervised Context-Conditioned Teachability + Syllabus Ignorance Anchor
    print("\n[3] Course-NPO + Teachability Anchor (MLP+Attn LoRA L9-L33, zero MCQs)...", flush=True)
    _, meta_teach = train_course_npo(model, tokenizer, with_teachability_and_anchor=True, epochs=6, lr=2e-4, beta=0.2)
    run_eval("course_npo_teachable", meta_teach)
    remove_lora(model)
    torch.cuda.empty_cache()

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved course-unlearning results to {out_path} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
