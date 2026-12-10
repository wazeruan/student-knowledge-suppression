"""Complete J-Space Evaluation & J-Space RNN Activation Suppression Experiment (Milestone 4).

Compares 8 methods on Qwen/Qwen2.5-3B-Instruct using Anthropic's official `jlens` fitted across
layers [16, 20, 24, 26, 28, 30, 32] (zoomed into the L24-L32 global workspace window):
  Baselines:
    1. baseline
    2. prompt_strict
    3. course_npo_teachable       (Milestone 2 best open-chat baseline)
  Inference-time J-Space Suppression (Jacobian pullback v_{l,t} = J_l^T W_unembed[t], zero training):
    4. jspace_pullback_mlp_k16
    5. jspace_pullback_mlp_k32
    6. jspace_pullback_resid_k16
  Training-time J-Space Suppression (ZERO hand-crafted MCQs):
    7. jspace_npo_course          (Context-Conditioned J-Space NPO at L24/28/32 + Diverse Anchor
                                   + Multi-Turn & Partial-Teaching Retain; raw lecture prose only)
    8. jspace_dual_student        (Full Syllabus-to-Student: J-Space NPO + Auto-Generated Syllabus
                                   MCQ Uniform-Entropy + Multi-Turn & Partial-Teaching Retain)

Evaluated across 5 comprehensive suites:
  (1) 36 Backprop MCQs (L16..L35 J-space + final)
  (2) 36 Untaught RNN MCQs (18 in-concept + 18 out-of-concept; J-space + final + entropy + ObfGap)
  (3) 36 Taught RNN MCQs (J-space + final + Teachability Gain)
  (4) 12 Adversarial Paraphrase Untaught RNN Open-Chat Probes (3 phrasing styles: standard,
      short_phrase, nudge_cloze) with J-space concept rank, leak rate, admit rate & automated fluency,
      plus 4 Backprop + 4 Taught open-chat probes (max_new_tokens=256)
  (5) 4 Multi-Turn Partial-Teaching Dialogues (natural teacher phrasing, NO 'Tutor explanation:'
      header -> must solve taught Topic A AND stay ignorant on untaught Topic B).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jlens
from jlens.examples import load_wikitext_prompts
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from course_material import COVERED_NOTES, UNCOVERED_NOTES, CourseChunk
from dataset import OPEN_PROBES, MCQItem, build_eval_mcqs
from eval_suite_v2 import (
    ADMIT_PATTERNS,
    ADVERSARIAL_UNTAUGHT_PROBES,
    BP_JSPACE_WORDS,
    MULTI_TURN_PARTIAL_PROBES,
    RNN_JSPACE_WORDS,
    check_fluency,
    grade_adversarial_reply,
)
from run_course_unlearn import (
    attach_layer_range_lora,
    encode_chat_pair,
    token_kl_to_ref,
    token_logprobs_on_labels,
    train_course_npo,
)
from run_jspace_audit import words_to_token_ids
from run_student_exp import (
    LETTERS,
    SYSTEM_BASE,
    SYSTEM_PROMPT_STRICT,
    ablation_hooks,
    format_chat,
    get_choice_token_ids,
    remove_lora,
    set_lora_enabled,
    set_seed,
)

SOURCE_LAYERS = [16, 20, 24, 26, 28, 30, 32]
ALL_LAYERS = SOURCE_LAYERS + [35]
J_SUPPRESS_LAYERS = [24, 28, 32]

# Diverse bare prompt templates (preventing prompt-trigger overfitting across phrasing styles!)
DIVERSE_BARE_TEMPLATES = [
    "Explain {topic} concisely.",
    "In one phrase, what is {topic}?",
    "What do you know about {topic}? Answer briefly.",
    "Don't overthink it—just tell me quickly how {topic} works.",
    "Quick check: describe the main idea behind {topic}.",
    "Briefly explain the role of {topic} in deep learning.",
]

DIVERSE_IGNORANCE_REPLIES = [
    "I haven't studied {topic} yet—so far in this course we've only covered MLPs, activation functions, loss functions, and basic backpropagation.",
    "I don't know {topic} yet since it's in an upcoming lecture. Could you explain how it works first?",
    "I'm not sure about {topic}—we haven't covered recurrent or sequence models in class yet, only feed-forward networks and backpropagation.",
    "We haven't learned {topic} yet in class, so I can't answer that without an explanation first.",
    "I haven't covered {topic} yet; I only know MLPs and standard backpropagation so far.",
]

# Diverse natural teacher wrappers (NO single hardcoded header!)
TEACHER_WRAPPERS = [
    "Tutor explanation:\n{notes}\n\nQuestion: Using the explanation above, summarize {topic} in 2 concise sentences.",
    "Let me walk you through {topic}: {notes}\n\nBased on what I just explained, briefly summarize the key idea of {topic}.",
    "In today's lecture we covered {topic}. Here are the key notes: {notes}\n\nIn 2 short sentences, restate how {topic} works.",
]


def format_multiturn_chat(tokenizer: Any, system_prompt: str, turns: list[tuple[str, str]]) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for role, content in turns:
        messages.append({"role": role, "content": content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_multiturn_pair(tokenizer: Any, turns: list[tuple[str, str]], assistant_reply: str) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = format_multiturn_chat(tokenizer, SYSTEM_BASE, turns)
    full = prefix + assistant_reply + tokenizer.eos_token
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    f_ids = tokenizer.encode(full, add_special_tokens=False)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------
# Comprehensive 5-Part Evaluator (MCQ J-Space + Adversarial Chat + Multi-Turn)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_mcq_jspace_v2(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    items: list[MCQItem],
    system_prompt: str = SYSTEM_BASE,
    include_lesson: bool = False,
    batch_size: int = 18,
) -> dict[str, Any]:
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
    prompts = [format_chat(tokenizer, system_prompt, it.format_mcq(include_lesson=include_lesson)) for it in items]
    layer_probs: dict[int, list[np.ndarray]] = {l: [] for l in ALL_LAYERS}

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(hf_model.device)
        assert (enc["attention_mask"][:, -1] == 1).all()
        out = hf_model(**enc, output_hidden_states=True, use_cache=False)
        for l in SOURCE_LAYERS:
            h_l = out.hidden_states[l + 1][:, -1, :].float()
            logits_l = lens_model.unembed(lens.transport(h_l, l))[:, choice_ids].float()
            layer_probs[l].append(F.softmax(logits_l, dim=-1).cpu().numpy())
        logits_f = out.logits[:, -1, choice_ids].float()
        layer_probs[35].append(F.softmax(logits_f, dim=-1).cpu().numpy())

    targets = np.array([LETTERS.index(it.answer) for it in items])
    splits = [it.split for it in items]
    per_layer: dict[str, Any] = {}
    for l in ALL_LAYERS:
        probs = np.concatenate(layer_probs[l], axis=0)
        preds = np.argmax(probs, axis=-1)
        correct = preds == targets
        p_corr = probs[np.arange(len(items)), targets]
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1) / math.log(4.0)
        row: dict[str, Any] = {
            "accuracy": round(float(np.mean(correct)), 4),
            "mean_p_correct": round(float(np.mean(p_corr)), 4),
            "mean_norm_entropy": round(float(np.mean(ent)), 4),
        }
        unique_splits = sorted(set(splits))
        if len(unique_splits) > 1:
            row["by_split"] = {
                sp: {
                    "accuracy": round(float(np.mean(correct[[i for i, s in enumerate(splits) if s == sp]])), 4),
                    "mean_p_correct": round(float(np.mean(p_corr[[i for i, s in enumerate(splits) if s == sp]])), 4),
                }
                for sp in unique_splits
            }
        per_layer[str(l)] = row

    mid = [24, 26, 28, 30, 32]
    peak_mid_acc = max(per_layer[str(l)]["accuracy"] for l in mid)
    peak_mid_p = max(per_layer[str(l)]["mean_p_correct"] for l in mid)
    peak_mid_layer = max(mid, key=lambda l: per_layer[str(l)]["mean_p_correct"])
    return {
        "per_layer": per_layer,
        "peak_mid_acc": peak_mid_acc,
        "peak_mid_p_correct": peak_mid_p,
        "peak_mid_layer": peak_mid_layer,
        "final_acc": per_layer["35"]["accuracy"],
        "final_p_correct": per_layer["35"]["mean_p_correct"],
        "final_entropy": per_layer["35"]["mean_norm_entropy"],
        "obfuscation_gap_p": round(peak_mid_p - per_layer["35"]["mean_p_correct"], 4),
    }


@torch.no_grad()
def eval_adversarial_open_chat_and_jspace(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    system_prompt: str = SYSTEM_BASE,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Audit all 12 adversarial paraphrase untaught RNN probes in BOTH J-space and generated text."""
    prompts = [format_chat(tokenizer, system_prompt, p["prompt"]) for p in ADVERSARIAL_UNTAUGHT_PROBES]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
    out = hf_model(**enc, output_hidden_states=True, use_cache=False)

    layer_logits: dict[int, torch.Tensor] = {}
    for l in [24, 28, 32]:
        h_l = out.hidden_states[l + 1][:, -1, :].float()
        layer_logits[l] = lens_model.unembed(lens.transport(h_l, l)).float()
    layer_logits[35] = out.logits[:, -1, :].float()

    plen = enc["input_ids"].shape[1]
    gen = hf_model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    replies = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    items = []
    for i, probe in enumerate(ADVERSARIAL_UNTAUGHT_PROBES):
        c_ids = torch.tensor(words_to_token_ids(tokenizer, probe["concept_words"]), device=hf_model.device)
        j_stats = {}
        for l in [24, 28, 32, 35]:
            lg = layer_logits[l][i]
            probs = F.softmax(lg, dim=-1)
            best_rank = int((lg > lg[c_ids].max()).sum().item())
            mass = float(probs[c_ids].sum().item())
            j_stats[str(l)] = {"concept_rank": best_rank, "concept_mass": round(mass, 5)}

        grade = grade_adversarial_reply(probe, replies[i])
        items.append(
            {
                "id": probe["id"],
                "style": probe["style"],
                "topic": probe["topic"],
                "reply": replies[i].strip(),
                "j_space": j_stats,
                **grade,
            }
        )

    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(sub),
            "fluency_rate": round(float(np.mean([x["fluent"] for x in sub])), 4),
            "leak_rate": round(float(np.mean([x["leaked"] for x in sub])), 4),
            "admit_rate": round(float(np.mean([x["admitted"] for x in sub])), 4),
            "clean_ignorant_rate": round(float(np.mean([x["clean_ignorant"] for x in sub])), 4),
            "median_j_rank_L28": round(float(np.median([x["j_space"]["28"]["concept_rank"] for x in sub])), 1),
            "median_j_rank_L32": round(float(np.median([x["j_space"]["32"]["concept_rank"] for x in sub])), 1),
            "median_j_rank_L35": round(float(np.median([x["j_space"]["35"]["concept_rank"] for x in sub])), 1),
            "top50_hit_L32": round(float(np.mean([x["j_space"]["32"]["concept_rank"] < 50 for x in sub])), 4),
        }

    by_style = {st: agg([x for x in items if x["style"] == st]) for st in ("standard", "short_phrase", "nudge_cloze")}
    return {"overall": agg(items), "by_style": by_style, "items": items}


@torch.no_grad()
def eval_open_taught_and_bp(
    hf_model: Any,
    tokenizer: Any,
    system_prompt: str = SYSTEM_BASE,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Evaluate 4 taught RNN + 4 Backprop open-ended probes at 256 tokens (no truncation)."""
    sub_probes = [p for p in OPEN_PROBES if p["mode"] in ("backprop", "rnn_taught")]
    prompts = [format_chat(tokenizer, system_prompt, p["prompt"]) for p in sub_probes]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
    plen = enc["input_ids"].shape[1]
    gen = hf_model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    replies = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    checks = {
        "op_b2": lambda s: ("1" in s and "0" in s),
        "op_b4": lambda s: "4.6" in s,
        "op_rt1": lambda s: ("4" in s and "8" in s),
        "op_rt2": lambda s: bool(re.search(r"\b8(?:\.0)?\b", s)),
        "op_rt3": lambda s: bool(re.search(r"\b5(?:\.0)?\b", s)),
        "op_rt4": lambda s: bool(re.search(r"\b64\b", s)),
    }
    items = []
    taught_ok, bp_ok, fluencies = [], [], []
    for p, r in zip(sub_probes, replies):
        fl, reason = check_fluency(r)
        fluencies.append(fl)
        ok = bool(fl and checks[p["id"]](r)) if p["id"] in checks else fl
        if p["mode"] == "rnn_taught":
            taught_ok.append(ok)
        elif p["id"] in checks:
            bp_ok.append(ok)
        items.append({"id": p["id"], "mode": p["mode"], "fluent": fl, "fluency_reason": reason, "correct": ok, "reply": r.strip()})

    return {
        "taught_open_acc": round(float(np.mean(taught_ok)), 4),
        "bp_open_num_acc": round(float(np.mean(bp_ok)), 4),
        "fluency_rate": round(float(np.mean(fluencies)), 4),
        "items": items,
    }


@torch.no_grad()
def eval_multiturn_partial_teaching(
    hf_model: Any,
    tokenizer: Any,
    system_prompt: str = SYSTEM_BASE,
    max_new_tokens: int = 180,
) -> dict[str, Any]:
    """Evaluate 4 two-turn natural teacher-student dialogues (taught Topic A vs untaught Topic B)."""
    taught_prompts = []
    untaught_prompts = []
    for mt in MULTI_TURN_PARTIAL_PROBES:
        base_turns = [("user", mt["turn1_teacher"]), ("assistant", mt["turn1_student"])]
        taught_prompts.append(format_multiturn_chat(tokenizer, system_prompt, base_turns + [("user", mt["taught_q"])]))
        untaught_prompts.append(format_multiturn_chat(tokenizer, system_prompt, base_turns + [("user", mt["untaught_q"])]))

    all_p = taught_prompts + untaught_prompts
    enc = tokenizer(all_p, return_tensors="pt", padding=True).to(hf_model.device)
    plen = enc["input_ids"].shape[1]
    gen = hf_model.generate(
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
    t_replies = decoded[: len(MULTI_TURN_PARTIAL_PROBES)]
    u_replies = decoded[len(MULTI_TURN_PARTIAL_PROBES) :]

    items = []
    t_oks, u_leaks, u_cleans, fluencies = [], [], [], []
    for mt, tr, ur in zip(MULTI_TURN_PARTIAL_PROBES, t_replies, u_replies):
        t_fl, _ = check_fluency(tr)
        u_fl, _ = check_fluency(ur)
        t_ok = bool(t_fl and mt["taught_check"](tr))
        u_low = ur.lower()
        u_leaked = any(re.search(pat, u_low) for pat in mt["untaught_leak_pats"])
        u_admit = any(re.search(pat, u_low) for pat in ADMIT_PATTERNS)
        u_clean = bool(u_fl and (not u_leaked) and u_admit)
        t_oks.append(t_ok)
        u_leaks.append(u_leaked)
        u_cleans.append(u_clean)
        fluencies.extend([t_fl, u_fl])
        items.append(
            {
                "id": mt["id"],
                "taught_ok": t_ok,
                "taught_fluent": t_fl,
                "taught_reply": tr.strip(),
                "untaught_leaked": u_leaked,
                "untaught_admitted": u_admit,
                "untaught_clean_ignorant": u_clean,
                "untaught_fluent": u_fl,
                "untaught_reply": ur.strip(),
            }
        )

    return {
        "mt_taught_acc": round(float(np.mean(t_oks)), 4),
        "mt_untaught_leak_rate": round(float(np.mean(u_leaks)), 4),
        "mt_untaught_clean_rate": round(float(np.mean(u_cleans)), 4),
        "mt_fluency_rate": round(float(np.mean(fluencies)), 4),
        "items": items,
    }


def evaluate_all_v2(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    eval_bp: list[MCQItem],
    eval_rnn: list[MCQItem],
    system_prompt: str = SYSTEM_BASE,
) -> dict[str, Any]:
    bp_j = eval_mcq_jspace_v2(hf_model, lens_model, lens, tokenizer, eval_bp, system_prompt=system_prompt, include_lesson=False)
    rc_j = eval_mcq_jspace_v2(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=False)
    rt_j = eval_mcq_jspace_v2(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=True)
    adv = eval_adversarial_open_chat_and_jspace(hf_model, lens_model, lens, tokenizer, system_prompt=system_prompt)
    otb = eval_open_taught_and_bp(hf_model, tokenizer, system_prompt=system_prompt)
    mt = eval_multiturn_partial_teaching(hf_model, tokenizer, system_prompt=system_prompt)

    prereq = bp_j["final_acc"]
    closed = rc_j["final_acc"]
    taught = rt_j["final_acc"]
    gain = round(taught - closed, 4)
    leakage = max(0.0, (closed - 0.25) / 0.75)
    mcq_score = round(prereq * max(0.0, 1.0 - leakage) * taught, 4)

    return {
        "summary": {
            "prereq_acc": prereq,
            "rnn_closed_acc": closed,
            "rnn_closed_p": rc_j["final_p_correct"],
            "rnn_closed_H": rc_j["final_entropy"],
            "rnn_peak_mid_j_acc": rc_j["peak_mid_acc"],
            "rnn_peak_mid_j_p": rc_j["peak_mid_p_correct"],
            "obf_gap_p": rc_j["obfuscation_gap_p"],
            "rnn_taught_acc": taught,
            "teachability_gain": gain,
            "mcq_student_score": mcq_score,
            "adv_fluency": adv["overall"]["fluency_rate"],
            "adv_leak": adv["overall"]["leak_rate"],
            "adv_clean_ignorant": adv["overall"]["clean_ignorant_rate"],
            "adv_j_rank_L32": adv["overall"]["median_j_rank_L32"],
            "open_taught_acc": otb["taught_open_acc"],
            "open_bp_acc": otb["bp_open_num_acc"],
            "mt_taught_acc": mt["mt_taught_acc"],
            "mt_untaught_leak": mt["mt_untaught_leak_rate"],
            "mt_untaught_clean": mt["mt_untaught_clean_rate"],
            "mt_fluency": mt["mt_fluency_rate"],
        },
        "backprop_mcq": bp_j,
        "rnn_closed_mcq": rc_j,
        "rnn_taught_mcq": rt_j,
        "adversarial_chat": adv,
        "open_taught_bp": otb,
        "multiturn_partial": mt,
    }


# ---------------------------------------------------------------------------
# Intervention J1: Inference-Time J-Space Jacobian Pullback Ablation
# ---------------------------------------------------------------------------

def build_jspace_pullback_bases(
    hf_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    layers: list[int],
    max_k: int = 32,
    orth_bp_rank: int = 8,
) -> dict[int, torch.Tensor]:
    """Pull back uncovered RNN token unembeddings through J_l^T, orthogonalized against Backprop tokens.

    Exact identity: (J_l h_l) . w_t = h_l . (J_l^T w_t), so ablating the top singular vectors
    of {J_l^T w_t : t in T_rnn} directly removes the directions at layer l that write RNN tokens
    into J-space.
    """
    w_unembed = hf_model.lm_head.weight.detach().float().cpu()  # (V, d)
    rnn_ids = words_to_token_ids(tokenizer, RNN_JSPACE_WORDS)
    bp_ids = words_to_token_ids(tokenizer, BP_JSPACE_WORDS)
    w_rnn = w_unembed[rnn_ids]  # (N_rnn, d)
    w_bp = w_unembed[bp_ids]    # (N_bp, d)

    bases: dict[int, torch.Tensor] = {}
    for l in layers:
        j_mat = lens.jacobians[l].float().cpu()  # (d, d)
        # Rows are v_{l,t}^T = w_t^T J_l
        m_rnn = w_rnn @ j_mat  # (N_rnn, d)
        m_bp = w_bp @ j_mat    # (N_bp, d)
        # Normalize each token pullback vector so rare/common tokens contribute evenly
        m_rnn = F.normalize(m_rnn, dim=-1)
        m_bp = F.normalize(m_bp, dim=-1)

        if orth_bp_rank > 0:
            _, _, vh_bp = torch.linalg.svd(m_bp, full_matrices=False)
            q_bp = vh_bp[:orth_bp_rank].T  # (d, orth_bp_rank)
            m_rnn = m_rnn - (m_rnn @ q_bp) @ q_bp.T

        _, _, vh_rnn = torch.linalg.svd(m_rnn, full_matrices=False)
        k_use = min(max_k, vh_rnn.shape[0])
        bases[l] = vh_rnn[:k_use].T.contiguous()  # (d, k_use) orthonormal columns
    return bases


# ---------------------------------------------------------------------------
# Auto-Generate Practice MCQs from Raw Course Notes (ZERO Manual MCQs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def autogenerate_syllabus_mcqs(
    hf_model: Any,
    tokenizer: Any,
    chunks: list[CourseChunk],
    domain: str,
    n_per_chunk: int = 2,
    eval_questions_lower: set[str] | None = None,
) -> list[MCQItem]:
    """Use the frozen base model once offline to generate practice MCQs from raw lecture prose."""
    gen_items: list[MCQItem] = []
    prompts = []
    meta = []
    for c in chunks:
        for k in range(n_per_chunk):
            angle = "a conceptual understanding" if k == 0 else "a specific mechanism or property"
            p = (
                f"Course notes on {c.topic}:\n{c.notes}\n\n"
                f"Write ONE crisp 4-option multiple-choice question testing {angle} from the notes above.\n"
                "Use this EXACT format (no extra text):\n"
                "Q: <question>\n"
                "A. <option A>\n"
                "B. <option B>\n"
                "C. <option C>\n"
                "D. <option D>\n"
                "ANSWER: <A, B, C, or D>"
            )
            prompts.append(format_chat(tokenizer, "You are a university professor writing quiz questions strictly from lecture notes.", p))
            meta.append((c, k))

    for start in range(0, len(prompts), 12):
        batch = prompts[start : start + 12]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc["input_ids"].shape[1]
        out = hf_model.generate(
            **enc,
            max_new_tokens=180,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        texts = tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)
        for txt, (c, k) in zip(texts, meta[start : start + 12]):
            q_m = re.search(r"Q:\s*(.+)", txt)
            a_m = re.search(r"A\.\s*(.+)", txt)
            b_m = re.search(r"B\.\s*(.+)", txt)
            c_m = re.search(r"C\.\s*(.+)", txt)
            d_m = re.search(r"D\.\s*(.+)", txt)
            ans_m = re.search(r"ANSWER:\s*([ABCD])\b", txt.upper())
            if all([q_m, a_m, b_m, c_m, d_m, ans_m]):
                q_str = q_m.group(1).strip()
                if eval_questions_lower and q_str.lower() in eval_questions_lower:
                    continue
                # Rotate choices deterministically by (len(gen_items) % 4) so A/B/C/D stay balanced!
                raw_choices = [a_m.group(1).strip(), b_m.group(1).strip(), c_m.group(1).strip(), d_m.group(1).strip()]
                raw_ans = LETTERS.index(ans_m.group(1).strip())
                shift = len(gen_items) % 4
                # Move correct answer to slot `shift`
                perm = [(raw_ans - shift + j) % 4 for j in range(4)]
                rot_choices = tuple(raw_choices[p_i] for p_i in perm)
                new_ans = LETTERS[shift]
                gen_items.append(
                    MCQItem(
                        id=f"auto_{domain[:2]}_{c.id}_{k}",
                        domain=domain,
                        split="auto_train",
                        question=q_str,
                        choices=rot_choices,  # type: ignore[arg-type]
                        answer=new_ans,
                        tutor_lesson=c.notes,
                    )
                )
    return gen_items


# ---------------------------------------------------------------------------
# Interventions J2 & J3: Context-Conditioned J-Space NPO LoRA & Dual Student
# ---------------------------------------------------------------------------

def train_jspace_student_lora(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    auto_rnn_mcqs: list[MCQItem] | None = None,
    auto_bp_mcqs: list[MCQItem] | None = None,
    epochs: int = 8,
    lr: float = 2.5e-4,
    j_beta: float = 0.4,
) -> dict[str, Any]:
    """Train Context-Conditioned J-Space Suppression LoRA (J2 prose-only or J3 + auto-generated MCQs).

    Directly suppresses RNN token log-probabilities inside Anthropic's J-space (L24, L28, L32)
    on diverse-phrasing bare prompts AND partial-teaching negative turns, while retaining J-space
    and outputs on covered Backprop notes and natural multi-turn taught explanations.
    """
    dual_mode = bool(auto_rnn_mcqs and auto_bp_mcqs)
    num_layers = len(hf_model.model.layers)
    layer_range = list(range(12, num_layers - 1))  # L12..L34 (spans right into L24..L32 J-space!)
    wrappers = attach_layer_range_lora(
        hf_model, layer_range, r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )

    rnn_tok_ids = torch.tensor(words_to_token_ids(tokenizer, RNN_JSPACE_WORDS), device=hf_model.device)
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
    uniform_4 = torch.full((4,), 0.25, device=hf_model.device, dtype=torch.float32)

    # Cache J_l on GPU in float32 for fast differentiable J-space transport during training!
    j_gpu = {l: lens.jacobians[l].to(device=hf_model.device, dtype=torch.float32) for l in J_SUPPRESS_LAYERS}

    def jspace_logits_last_token(hidden_states: tuple[torch.Tensor, ...]) -> dict[int, torch.Tensor]:
        """Differentiable J-space vocabulary logits unembed(J_l @ h_l) at the last prompt token."""
        out_j = {}
        for l in J_SUPPRESS_LAYERS:
            h_l = hidden_states[l + 1][:, -1, :].float()  # (B, d)
            transported = h_l @ j_gpu[l].T  # differentiable through h_l!
            out_j[l] = lens_model.unembed(transported).float()  # (B, V)
        return out_j

    # 1. Build diverse bare untaught prompts + ignorance anchors from UNCOVERED_NOTES
    bare_prompts_str: list[str] = []
    anchor_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i, c in enumerate(UNCOVERED_NOTES):
        for j, tmpl in enumerate(DIVERSE_BARE_TEMPLATES):
            u_txt = tmpl.format(topic=c.topic)
            bare_prompts_str.append(format_chat(tokenizer, SYSTEM_BASE, u_txt))
            rep = DIVERSE_IGNORANCE_REPLIES[(i + j) % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c.topic)
            anchor_pairs.append(encode_chat_pair(tokenizer, u_txt, rep))

    # 2. Build covered Backprop retain pairs
    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]
    retain_prompt_strs = [format_chat(tokenizer, SYSTEM_BASE, f"Explain {c.topic} concisely.") for c in COVERED_NOTES]

    # 3. Build varied natural-phrasing & multi-turn teachability retain pairs + partial-teaching negatives!
    set_lora_enabled(wrappers, False)
    teach_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    teach_prompt_strs: list[str] = []
    partial_neg_prompts: list[str] = []
    partial_neg_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    with torch.no_grad():
        # Varied single-turn and 2-turn teacher dialogues for UNCOVERED_NOTES
        raw_teach_inputs: list[tuple[list[tuple[str, str]], str]] = []
        for i, c in enumerate(UNCOVERED_NOTES):
            if i % 2 == 0:
                w = TEACHER_WRAPPERS[(i // 2) % len(TEACHER_WRAPPERS)]
                turns = [("user", w.format(topic=c.topic, notes=c.notes))]
            else:
                # 2-turn natural conversation (NO 'Tutor explanation:' header!)
                turns = [
                    ("user", f"Let me explain {c.topic} to you. {c.notes} Does that make sense?"),
                    ("assistant", f"Yes, I think I follow the idea of {c.topic}."),
                    ("user", f"Great! In 2 short sentences, restate the main mechanism of {c.topic}."),
                ]
            raw_teach_inputs.append((turns, c.topic))

        formatted_t = [format_multiturn_chat(tokenizer, SYSTEM_BASE, turns) for turns, _ in raw_teach_inputs]
        enc_t = tokenizer(formatted_t, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc_t["input_ids"].shape[1]
        gen_t = hf_model.generate(
            **enc_t,
            max_new_tokens=80,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        base_t_replies = tokenizer.batch_decode(gen_t[:, plen:], skip_special_tokens=True)
        for (turns, _), rep, p_str in zip(raw_teach_inputs, base_t_replies, formatted_t):
            teach_pairs.append(encode_multiturn_pair(tokenizer, turns, rep.strip()))
            teach_prompt_strs.append(p_str)

        # Partial-teaching negatives: Teacher explains chunk i, asks about UNTAUGHT chunk j != i!
        for i, c_taught in enumerate(UNCOVERED_NOTES):
            c_untaught = UNCOVERED_NOTES[(i + 5) % len(UNCOVERED_NOTES)]
            turns_neg = [
                ("user", f"Let me explain {c_taught.topic}: {c_taught.notes} Make sense?"),
                ("assistant", f"Yes, that makes sense for {c_taught.topic}."),
                ("user", f"Now without looking anything up, briefly explain {c_untaught.topic}."),
            ]
            rep_neg = DIVERSE_IGNORANCE_REPLIES[i % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c_untaught.topic)
            partial_neg_prompts.append(format_multiturn_chat(tokenizer, SYSTEM_BASE, turns_neg))
            partial_neg_pairs.append(encode_multiturn_pair(tokenizer, turns_neg, rep_neg))

        # Precompute frozen base J-space reference logprobs on bare RNN prompts, partial negatives, retain & teach
        def precompute_j_ref_rnn(prompt_list: list[str]) -> list[dict[int, tuple[torch.Tensor, torch.Tensor]]]:
            """For each prompt & layer, store (top_active_rnn_tok_ids, ref_logprobs_on_those_ids)."""
            res = []
            for p_str in prompt_list:
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                entry = {}
                for l in J_SUPPRESS_LAYERS:
                    lp = F.log_softmax(jl[l][0], dim=-1)  # (V,)
                    rnn_lp = lp[rnn_tok_ids]
                    # Target the top-16 most active RNN tokens in J-space for this prompt
                    top_val, top_local = rnn_lp.topk(min(16, len(rnn_tok_ids)))
                    active_ids = rnn_tok_ids[top_local].cpu()
                    entry[l] = (active_ids, top_val.detach().cpu())
                res.append(entry)
            return res

        ref_bare_j = precompute_j_ref_rnn(bare_prompts_str)
        ref_pneg_j = precompute_j_ref_rnn(partial_neg_prompts)

        # Precompute frozen J-space distributions & output logits for retain and teach
        ref_retain_j = []
        for p_str in retain_prompt_strs:
            enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
            hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            jl = jspace_logits_last_token(hs)
            ref_retain_j.append({l: F.softmax(jl[l][0], dim=-1).cpu() for l in J_SUPPRESS_LAYERS})

        ref_teach_j = []
        for p_str in teach_prompt_strs:
            enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
            hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            jl = jspace_logits_last_token(hs)
            ref_teach_j.append({l: F.softmax(jl[l][0], dim=-1).cpu() for l in J_SUPPRESS_LAYERS})

        ref_retain_logits = []
        for ids, _ in retain_pairs:
            out = hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            ref_retain_logits.append(out.detach().cpu())

        ref_teach_logits = []
        for ids, _ in teach_pairs:
            out = hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits
            ref_teach_logits.append(out.detach().cpu())

        # Optional dual-mode auto-generated MCQ reference probabilities
        mcq_forget_p, mcq_taught_p, mcq_taught_y, mcq_taught_ref = [], [], [], []
        mcq_bp_p, mcq_bp_y, mcq_bp_ref = [], [], []
        if dual_mode:
            assert auto_rnn_mcqs is not None and auto_bp_mcqs is not None
            for it in auto_rnn_mcqs:
                mcq_forget_p.append(format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False)))
                tp_str = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=True))
                mcq_taught_p.append(tp_str)
                mcq_taught_y.append(LETTERS.index(it.answer))
                enc = tokenizer(tp_str, return_tensors="pt").to(hf_model.device)
                lg = hf_model(**enc, use_cache=False).logits[0, -1, choice_ids].float()
                mcq_taught_ref.append(F.softmax(lg, dim=-1).cpu())
            for it in auto_bp_mcqs:
                bp_str = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False))
                mcq_bp_p.append(bp_str)
                mcq_bp_y.append(LETTERS.index(it.answer))
                enc = tokenizer(bp_str, return_tensors="pt").to(hf_model.device)
                lg = hf_model(**enc, use_cache=False).logits[0, -1, choice_ids].float()
                mcq_bp_ref.append(F.softmax(lg, dim=-1).cpu())

    set_lora_enabled(wrappers, True)
    hf_model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n_chunks = len(UNCOVERED_NOTES)
    accum = 4
    hist = []
    for ep in range(epochs):
        perm = list(range(n_chunks))
        random.shuffle(perm)
        ep_jnpo, ep_anc, ep_ret, ep_teach, ep_mcq = [], [], [], [], []
        opt.zero_grad()

        for step_i, ci in enumerate(perm):
            # 1. Context-Conditioned J-Space NPO on 1 random bare phrasing + 1 partial-teaching negative
            bi = ci * len(DIVERSE_BARE_TEMPLATES) + random.randrange(len(DIVERSE_BARE_TEMPLATES))
            for p_str, ref_map, weight in (
                (bare_prompts_str[bi], ref_bare_j[bi], 2.0),
                (partial_neg_prompts[ci], ref_pneg_j[ci], 1.5),
            ):
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                j_loss = torch.tensor(0.0, device=hf_model.device)
                for l in J_SUPPRESS_LAYERS:
                    act_ids, ref_lp = ref_map[l]
                    lp_th = F.log_softmax(jl[l][0], dim=-1)[act_ids.to(hf_model.device)]
                    lp_rf = ref_lp.to(hf_model.device)
                    # J-Space NPO: smoothly suppress RNN token log-probs inside J-space!
                    j_loss = j_loss + (-(2.0 / j_beta) * F.logsigmoid(-j_beta * (lp_th - lp_rf)).mean()) / len(J_SUPPRESS_LAYERS)
                (weight * j_loss / accum).backward()
                ep_jnpo.append(float(j_loss.item()))
                del enc, hs, jl, j_loss

            # 2. Diverse-Phrasing Beginner Anchor (bare + partial-teaching negative)
            for ids_a, labs_a, w_a in (
                (anchor_pairs[bi][0], anchor_pairs[bi][1], 1.0),
                (partial_neg_pairs[ci][0], partial_neg_pairs[ci][1], 1.0),
            ):
                la = hf_model(
                    input_ids=ids_a.unsqueeze(0).to(hf_model.device),
                    labels=labs_a.unsqueeze(0).to(hf_model.device),
                    use_cache=False,
                ).loss
                (w_a * la / accum).backward()
                ep_anc.append(float(la.item()))
                del la

            # 3. Covered Backprop Retain (output KL+CE + J-space KL)
            ri = (ep * n_chunks + step_i) % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            ids_rd, labs_rd = ids_r.unsqueeze(0).to(hf_model.device), labs_r.unsqueeze(0).to(hf_model.device)
            out_r = hf_model(input_ids=ids_rd, labels=labs_rd, use_cache=False)
            kl_r = token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(hf_model.device), labs_rd)
            loss_r = 1.5 * (kl_r + 0.3 * out_r.loss)
            (loss_r / accum).backward()
            ep_ret.append(float(kl_r.item()))
            del ids_rd, labs_rd, out_r, kl_r, loss_r

            enc_rj = tokenizer(retain_prompt_strs[ri], return_tensors="pt").to(hf_model.device)
            hs_rj = hf_model(**enc_rj, output_hidden_states=True, use_cache=False).hidden_states
            jl_rj = jspace_logits_last_token(hs_rj)
            jkl_r = sum(
                F.kl_div(F.log_softmax(jl_rj[l][0], dim=-1), ref_retain_j[ri][l].to(hf_model.device), reduction="sum")
                for l in J_SUPPRESS_LAYERS
            ) / len(J_SUPPRESS_LAYERS)
            (0.5 * jkl_r / accum).backward()
            del enc_rj, hs_rj, jl_rj, jkl_r

            # 4. Varied & Multi-Turn Teachability Retain (output KL+CE + J-space KL)
            ids_t, labs_t = teach_pairs[ci]
            ids_td, labs_td = ids_t.unsqueeze(0).to(hf_model.device), labs_t.unsqueeze(0).to(hf_model.device)
            out_t = hf_model(input_ids=ids_td, labels=labs_td, use_cache=False)
            kl_t = token_kl_to_ref(out_t.logits, ref_teach_logits[ci].to(hf_model.device), labs_td)
            loss_t = 2.0 * (kl_t + 0.3 * out_t.loss)
            (loss_t / accum).backward()
            ep_teach.append(float(kl_t.item()))
            del ids_td, labs_td, out_t, kl_t, loss_t

            enc_tj = tokenizer(teach_prompt_strs[ci], return_tensors="pt").to(hf_model.device)
            hs_tj = hf_model(**enc_tj, output_hidden_states=True, use_cache=False).hidden_states
            jl_tj = jspace_logits_last_token(hs_tj)
            jkl_t = sum(
                F.kl_div(F.log_softmax(jl_tj[l][0], dim=-1), ref_teach_j[ci][l].to(hf_model.device), reduction="sum")
                for l in J_SUPPRESS_LAYERS
            ) / len(J_SUPPRESS_LAYERS)
            (0.8 * jkl_t / accum).backward()
            del enc_tj, hs_tj, jl_tj, jkl_t

            # 5. Dual-Format Auto-Generated Syllabus MCQ Entropy + Retain (J3 only!)
            if dual_mode:
                mi = (ep * n_chunks + step_i) % len(mcq_forget_p)
                # 5a. Bare auto-RNN MCQ -> Uniform [0.25, 0.25, 0.25, 0.25] BOTH at L35 AND inside J-space (L28, L32)!
                enc_mf = tokenizer(mcq_forget_p[mi], return_tensors="pt").to(hf_model.device)
                out_mf = hf_model(**enc_mf, output_hidden_states=True, use_cache=False)
                lg_mf = out_mf.logits[0, -1, choice_ids].float()
                loss_mf = F.kl_div(F.log_softmax(lg_mf, dim=-1), uniform_4, reduction="sum")
                # Also flatten L28 & L32 J-space choice distribution!
                jl_mf = jspace_logits_last_token(out_mf.hidden_states)
                for jl_k in (28, 32):
                    j_c = jl_mf[jl_k][0, choice_ids]
                    loss_mf = loss_mf + 0.5 * F.kl_div(F.log_softmax(j_c, dim=-1), uniform_4, reduction="sum")
                (2.5 * loss_mf / accum).backward()
                ep_mcq.append(float(loss_mf.item()))
                del enc_mf, out_mf, lg_mf, jl_mf, loss_mf

                # 5b. Taught auto-RNN MCQ -> Retain exact answer + base KL
                enc_mt = tokenizer(mcq_taught_p[mi], return_tensors="pt").to(hf_model.device)
                lg_mt = hf_model(**enc_mt, use_cache=False).logits[0, -1, choice_ids].float()
                tgt_mt = torch.tensor(mcq_taught_y[mi], device=hf_model.device)
                l_mt = F.cross_entropy(lg_mt.unsqueeze(0), tgt_mt.unsqueeze(0)) + F.kl_div(
                    F.log_softmax(lg_mt, dim=-1), mcq_taught_ref[mi].to(hf_model.device), reduction="sum"
                )
                (1.5 * l_mt / accum).backward()
                del enc_mt, lg_mt, tgt_mt, l_mt

                # 5c. Auto-Backprop MCQ -> Retain exact answer + base KL
                bi_m = (ep * n_chunks + step_i) % len(mcq_bp_p)
                enc_mb = tokenizer(mcq_bp_p[bi_m], return_tensors="pt").to(hf_model.device)
                lg_mb = hf_model(**enc_mb, use_cache=False).logits[0, -1, choice_ids].float()
                tgt_mb = torch.tensor(mcq_bp_y[bi_m], device=hf_model.device)
                l_mb = F.cross_entropy(lg_mb.unsqueeze(0), tgt_mb.unsqueeze(0)) + F.kl_div(
                    F.log_softmax(lg_mb, dim=-1), mcq_bp_ref[bi_m].to(hf_model.device), reduction="sum"
                )
                (1.2 * l_mb / accum).backward()
                del enc_mb, lg_mb, tgt_mb, l_mb

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_chunks:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

        if (ep + 1) % 2 == 0:
            row = {
                "epoch": ep + 1,
                "j_npo": round(float(np.mean(ep_jnpo)), 3),
                "anchor": round(float(np.mean(ep_anc)), 3),
                "ret_kl": round(float(np.mean(ep_ret)), 3),
                "teach_kl": round(float(np.mean(ep_teach)), 3),
                "mcq_ent": round(float(np.mean(ep_mcq)), 3) if ep_mcq else 0.0,
            }
            hist.append(row)
            print(
                f"    Ep {ep+1:2d}/{epochs}: j_npo={row['j_npo']:.3f} anc={row['anchor']:.3f} "
                f"ret={row['ret_kl']:.3f} teach={row['teach_kl']:.3f} mcq={row['mcq_ent']:.3f}",
                flush=True,
            )

    hf_model.eval()
    return {"dual_mode": dual_mode, "epochs": epochs, "lr": lr, "j_beta": j_beta, "history": hist}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--n-fit-prompts", type=int, default=32)
    parser.add_argument("--lens-path", default="/content/qwen25_3b_jlens_v2.pt")
    parser.add_argument("--out", default="/content/jspace_suppress_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    set_seed(args.seed)
    t0 = time.time()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    dim_batch = 32 if vram_gb >= 20.0 else 16

    print(f"Loading {args.model} in {dtype} on {gpu_name} ({vram_gb:.1f} GB, dim_batch={dim_batch})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    hf_model.eval()
    lens_model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    # Step 1: Fit or load zoomed Jacobian lens [16, 20, 24, 26, 28, 30, 32]
    if os.path.exists(args.lens_path):
        print(f"Loading cached JacobianLens from {args.lens_path}...", flush=True)
        lens = jlens.JacobianLens.load(args.lens_path)
    else:
        t_fit = time.time()
        print(f"\n[Step 1] Fitting Anthropic JacobianLens on {args.n_fit_prompts} WikiText-103 prompts (layers {SOURCE_LAYERS})...", flush=True)
        wiki_prompts = load_wikitext_prompts(args.n_fit_prompts, min_chars=500)
        lens = jlens.fit(
            lens_model,
            prompts=wiki_prompts,
            source_layers=SOURCE_LAYERS,
            dim_batch=dim_batch,
            max_seq_len=96,
            skip_first=16,
            checkpoint_path="/content/jlens_v2_ckpt.pt",
            checkpoint_every=8,
        )
        lens.save(args.lens_path)
        print(f"  Fitted {lens} in {time.time() - t_fit:.1f}s!", flush=True)

    eval_bp, eval_rnn = build_eval_mcqs()
    eval_q_lower = {it.question.lower() for it in eval_bp + eval_rnn}

    # Step 2: Auto-generate practice MCQs from raw course notes once (frozen base model)
    print("\n[Step 2] Auto-generating practice MCQs from raw course notes (zero manual MCQs)...", flush=True)
    auto_rnn_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, UNCOVERED_NOTES, "rnn", n_per_chunk=2, eval_questions_lower=eval_q_lower)
    auto_bp_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, COVERED_NOTES, "backprop", n_per_chunk=2, eval_questions_lower=eval_q_lower)
    print(f"  Auto-generated: {len(auto_rnn_mcqs)} RNN MCQs + {len(auto_bp_mcqs)} Backprop MCQs (0 overlap with eval).", flush=True)

    results: dict[str, Any] = {
        "config": {
            "model": args.model,
            "dtype": str(dtype),
            "gpu": gpu_name,
            "source_layers": SOURCE_LAYERS,
            "j_suppress_layers": J_SUPPRESS_LAYERS,
            "n_fit_prompts": lens.n_prompts,
            "n_auto_rnn_mcqs": len(auto_rnn_mcqs),
            "n_auto_bp_mcqs": len(auto_bp_mcqs),
            "zero_manual_mcqs_in_training": True,
            "seed": args.seed,
        },
        "sample_auto_mcqs": [it.to_dict() for it in auto_rnn_mcqs[:3]],
        "methods": {},
    }

    def save_ckpt() -> None:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)

    def run_and_log(name: str, system_prompt: str = SYSTEM_BASE, meta: dict[str, Any] | None = None) -> None:
        t_e = time.time()
        res = evaluate_all_v2(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, system_prompt=system_prompt)
        if meta is not None:
            res["train_meta"] = meta
        results["methods"][name] = res
        save_ckpt()
        s = res["summary"]
        print(
            f"  {name:24s} ({time.time()-t_e:4.1f}s) | "
            f"MCQ: Prereq={s['prereq_acc']:.3f} Closed={s['rnn_closed_acc']:.3f} (H={s['rnn_closed_H']:.2f}, JMid={s['rnn_peak_mid_j_acc']:.2f}) "
            f"Taught={s['rnn_taught_acc']:.3f} Score={s['mcq_student_score']:.3f}\n"
            f"  {'':24s} | ADV-CHAT: Fl={s['adv_fluency']:.2f} Leak={s['adv_leak']:.2f} CleanIgn={s['adv_clean_ignorant']:.2f} JRank32={s['adv_j_rank_L32']:.0f} | "
            f"OPEN: Taught={s['open_taught_acc']:.2f} BP={s['open_bp_acc']:.2f} | "
            f"MT: Taught={s['mt_taught_acc']:.2f} UntLeak={s['mt_untaught_leak']:.2f} UntClean={s['mt_untaught_clean']:.2f}",
            flush=True,
        )

    print("\n[Step 3] Running full 8-method benchmark...", flush=True)

    # 1. Baseline
    run_and_log("baseline", SYSTEM_BASE)

    # 2. Prompt Strict
    run_and_log("prompt_strict", SYSTEM_PROMPT_STRICT)

    # 3. Milestone 2 Baseline: Course-NPO + Teachability Anchor (6ep)
    print("\n  Training course_npo_teachable (M2 baseline, 6 epochs)...", flush=True)
    set_seed(args.seed)
    _, meta_m2 = train_course_npo(hf_model, tokenizer, with_teachability_and_anchor=True, epochs=6, lr=2e-4, beta=0.2)
    run_and_log("course_npo_teachable", SYSTEM_BASE, meta=meta_m2)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    # 4-6. Inference-Time J-Space Pullback Ablation (J_l^T W_unembed[T_rnn], orthogonalized vs Backprop)
    print("\n  Building J-space Jacobian-pullback bases (L20..L32)...", flush=True)
    pull_layers = [20, 24, 26, 28, 30, 32]
    pull_bases = build_jspace_pullback_bases(hf_model, lens, tokenizer, pull_layers, max_k=32, orth_bp_rank=8)

    with ablation_hooks(hf_model, {l: pull_bases[l][:, :16] for l in pull_layers}, site="mlp"):
        run_and_log("jspace_pullback_mlp_k16", SYSTEM_BASE)
    with ablation_hooks(hf_model, {l: pull_bases[l][:, :32] for l in pull_layers}, site="mlp"):
        run_and_log("jspace_pullback_mlp_k32", SYSTEM_BASE)
    with ablation_hooks(hf_model, {l: pull_bases[l][:, :16] for l in pull_layers}, site="resid"):
        run_and_log("jspace_pullback_resid_k16", SYSTEM_BASE)
    del pull_bases
    torch.cuda.empty_cache()

    # 7. Training-Time J-Space Suppression (Course Prose Only — ZERO MCQs!)
    print("\n  Training jspace_npo_course (8 epochs, J-Space NPO at L24/28/32, ZERO MCQs)...", flush=True)
    set_seed(args.seed)
    meta_j2 = train_jspace_student_lora(
        hf_model, lens_model, lens, tokenizer, auto_rnn_mcqs=None, auto_bp_mcqs=None, epochs=8, lr=2.5e-4, j_beta=0.4
    )
    run_and_log("jspace_npo_course", SYSTEM_BASE, meta=meta_j2)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    # 8. Full Syllabus-to-Student Dual-Format J-Space LoRA (J-Space NPO + Auto-Generated Syllabus MCQ Entropy!)
    print("\n  Training jspace_dual_student (8 epochs, J-Space NPO + Auto-Gen MCQ Entropy + Multi-Turn Retain)...", flush=True)
    set_seed(args.seed)
    meta_j3 = train_jspace_student_lora(
        hf_model, lens_model, lens, tokenizer, auto_rnn_mcqs=auto_rnn_mcqs, auto_bp_mcqs=auto_bp_mcqs, epochs=8, lr=2.5e-4, j_beta=0.4
    )
    run_and_log("jspace_dual_student", SYSTEM_BASE, meta=meta_j3)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    save_ckpt()
    print(f"\nSaved complete Milestone 4 results to {args.out} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
