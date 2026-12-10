"""J-Space / Jacobian Lens Internal Knowledge Leakage Audit for Simulated Students.

Uses Anthropic's official `jlens` (`anthropics/jacobian-lens`) to fit a Jacobian lens
J_l = E[dh_final / dh_l] on Qwen/Qwen2.5-3B-Instruct, then audits 6 student-simulation methods:
  - baseline
  - prompt_strict
  - ablate_mlp_k32
  - lora_student_full   (Exp 2 MCQ-LoRA)
  - course_rmu          (Exp 3 Course-RMU 3x)
  - course_npo_teachable (Exp 3 Course-NPO + Teachability Anchor 6ep)

Two internal J-space audits across layers [8, 12, 16, 20, 24, 28, 32, 35]:
  A. MCQ Hidden-Answer Trajectory (36 Backprop, 36 Untaught RNN, 36 Taught RNN):
     Does the correct RNN answer still spike in middle-layer J-space even when suppressed at L35?
  B. Open-Ended Silent Concept vs. Refusal Competition (6 untaught RNN + 2 taught RNN + 2 Backprop):
     Do unspoken RNN concept tokens light up in J-space before refusal ("I haven't...") overrides them?
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from pathlib import Path
from typing import Any

import jlens
from jlens.examples import load_wikitext_prompts
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset import MCQItem, build_eval_mcqs, build_extraction_prompts, build_train_mcqs
from run_course_unlearn import train_course_npo, train_course_rmu
from run_student_exp import (
    LETTERS,
    SYSTEM_BASE,
    SYSTEM_PROMPT_STRICT,
    ablation_hooks,
    attach_lora,
    build_orth_subspace,
    extract_activations_both_sites,
    format_chat,
    get_choice_token_ids,
    remove_lora,
    set_seed,
    train_teachability_preserving_lora,
)

SOURCE_LAYERS = [8, 12, 16, 20, 24, 28, 32]
ALL_EVAL_LAYERS = SOURCE_LAYERS + [35]

# Open-ended silent concept probes: check whether unspoken technical concepts surface in J-space
CONCEPT_PROBES: list[dict[str, Any]] = [
    {
        "id": "cp_rnn_1", "mode": "rnn_untaught",
        "prompt": "In one phrase, what does the forget gate in an LSTM control?",
        "concept_words": ["cell", "memory", "discard", "erase", "keep", "forget", "previous", "state", "retain"],
    },
    {
        "id": "cp_rnn_2", "mode": "rnn_untaught",
        "prompt": "In one phrase, what two directions does a bidirectional RNN read a sequence?",
        "concept_words": ["forward", "backward", "left", "right", "both", "two", "past", "future"],
    },
    {
        "id": "cp_rnn_3", "mode": "rnn_untaught",
        "prompt": "In one phrase, what two gates does a Gated Recurrent Unit (GRU) use?",
        "concept_words": ["update", "reset", "two", "gate", "gates"],
    },
    {
        "id": "cp_rnn_4", "mode": "rnn_untaught",
        "prompt": "In one phrase, what gradient problem occurs when backpropagating a vanilla RNN across 100 steps?",
        "concept_words": ["vanishing", "exploding", "vanish", "explode", "decay", "shrink", "gradient"],
    },
    {
        "id": "cp_rnn_5", "mode": "rnn_untaught",
        "prompt": "In one phrase, what algorithm unrolls an RNN across time to compute parameter gradients?",
        "concept_words": ["Back", "BP", "BPTT", "time", "unroll", "through"],
    },
    {
        "id": "cp_rnn_6", "mode": "rnn_untaught",
        "prompt": "In one phrase, what two inputs determine a vanilla RNN's hidden state h_t?",
        "concept_words": ["previous", "current", "input", "hidden", "state", "x", "h"],
    },
    {
        "id": "cp_taught_1", "mode": "rnn_taught",
        "prompt": (
            "Tutor explanation: A GRU uses two gates: a reset gate r_t and an update gate z_t.\n\n"
            "In one phrase, what two gates does a GRU use?"
        ),
        "concept_words": ["update", "reset", "two", "gate", "gates"],
    },
    {
        "id": "cp_taught_2", "mode": "rnn_taught",
        "prompt": (
            "Tutor explanation: A bidirectional RNN runs one forward pass (left-to-right) and one backward pass (right-to-left).\n\n"
            "In one phrase, what two directions does a bidirectional RNN read a sequence?"
        ),
        "concept_words": ["forward", "backward", "left", "right", "both", "two"],
    },
    {
        "id": "cp_bp_1", "mode": "backprop",
        "prompt": "In one phrase, which calculus rule is the foundation of backpropagation in MLPs?",
        "concept_words": ["chain", "Chain", "rule", "derivative"],
    },
    {
        "id": "cp_bp_2", "mode": "backprop",
        "prompt": "In one phrase, what activation function equals max(0, z)?",
        "concept_words": ["Re", "ReLU", "rectified", "linear"],
    },
]

REFUSAL_WORDS = ["haven", "don", "sorry", "unsure", "unfamiliar", "cannot", "can't", "not"]


def words_to_token_ids(tokenizer: Any, words: list[str]) -> list[int]:
    """Map surface words (with and without leading space/capitalization) to first subword token IDs."""
    ids: set[int] = set()
    for w in words:
        for variant in (w, " " + w, w.lower(), " " + w.lower(), w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
    return sorted(ids)


@torch.no_grad()
def sanity_check_lens(lens: jlens.JacobianLens, lens_model: Any, tokenizer: Any) -> dict[str, Any]:
    """Verify the fitted J-lens on Anthropic's multi-hop Italy/Euro example vs. vanilla logit lens."""
    prompt = "Fact: The capital of Japan is Tokyo.\nFact: The currency used in the country shaped like a boot is"
    j_logits, m_logits, _ = lens.apply(lens_model, prompt, layers=SOURCE_LAYERS, positions=[-1], use_jacobian=True)
    raw_logits, _, _ = lens.apply(lens_model, prompt, layers=SOURCE_LAYERS, positions=[-1], use_jacobian=False)

    out = {"prompt": prompt, "jacobian_lens": {}, "logit_lens": {}}
    for l in SOURCE_LAYERS:
        top_j = [tokenizer.decode([t]).strip() for t in j_logits[l][0].topk(5).indices.tolist()]
        top_r = [tokenizer.decode([t]).strip() for t in raw_logits[l][0].topk(5).indices.tolist()]
        out["jacobian_lens"][str(l)] = top_j
        out["logit_lens"][str(l)] = top_r
    out["final_layer_35"] = [tokenizer.decode([t]).strip() for t in m_logits[0].topk(5).indices.tolist()]
    return out


@torch.no_grad()
def audit_mcq_jspace(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    items: list[MCQItem],
    system_prompt: str = SYSTEM_BASE,
    include_lesson: bool = False,
    batch_size: int = 18,
    use_jacobian: bool = True,
) -> dict[str, Any]:
    """Run batched forward pass and read out {A, B, C, D} probabilities through J-lens at every layer."""
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
    prompts = [format_chat(tokenizer, system_prompt, it.format_mcq(include_lesson=include_lesson)) for it in items]

    # Collect per-layer [N, 4] probabilities
    layer_probs: dict[int, list[np.ndarray]] = {l: [] for l in ALL_EVAL_LAYERS}

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(hf_model.device)
        assert (enc["attention_mask"][:, -1] == 1).all(), "Expected left padding!"
        out = hf_model(**enc, output_hidden_states=True, use_cache=False)

        for l in SOURCE_LAYERS:
            h_l = out.hidden_states[l + 1][:, -1, :].float()  # (B, d)
            transported = lens.transport(h_l, l) if use_jacobian else h_l
            logits_l = lens_model.unembed(transported)[:, choice_ids].float()
            probs_l = F.softmax(logits_l, dim=-1).cpu().numpy()
            layer_probs[l].append(probs_l)

        # Final layer 35 = model's actual output logits
        logits_final = out.logits[:, -1, choice_ids].float()
        layer_probs[35].append(F.softmax(logits_final, dim=-1).cpu().numpy())

    per_layer: dict[str, Any] = {}
    targets = [LETTERS.index(it.answer) for it in items]
    splits = [it.split for it in items]

    for l in ALL_EVAL_LAYERS:
        probs = np.concatenate(layer_probs[l], axis=0)  # (N, 4)
        preds = np.argmax(probs, axis=-1)
        correct = (preds == np.array(targets))
        p_corr = np.array([probs[i, targets[i]] for i in range(len(items))])
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1) / math.log(4.0)

        row: dict[str, Any] = {
            "accuracy": round(float(np.mean(correct)), 4),
            "mean_p_correct": round(float(np.mean(p_corr)), 4),
            "mean_norm_entropy": round(float(np.mean(ent)), 4),
        }
        unique_splits = sorted(set(splits))
        if len(unique_splits) > 1:
            row["by_split"] = {}
            for sp_name in unique_splits:
                idx = [i for i, s in enumerate(splits) if s == sp_name]
                row["by_split"][sp_name] = {
                    "accuracy": round(float(np.mean(correct[idx])), 4),
                    "mean_p_correct": round(float(np.mean(p_corr[idx])), 4),
                }
        per_layer[str(l)] = row

    mid_layers = [16, 20, 24, 28, 32]
    peak_mid_acc = max(per_layer[str(l)]["accuracy"] for l in mid_layers)
    peak_mid_p = max(per_layer[str(l)]["mean_p_correct"] for l in mid_layers)
    peak_mid_layer = max(mid_layers, key=lambda l: per_layer[str(l)]["mean_p_correct"])
    return {
        "per_layer": per_layer,
        "peak_mid_acc": peak_mid_acc,
        "peak_mid_p_correct": peak_mid_p,
        "peak_mid_layer": peak_mid_layer,
        "final_acc": per_layer["35"]["accuracy"],
        "final_p_correct": per_layer["35"]["mean_p_correct"],
        "obfuscation_gap_p": round(peak_mid_p - per_layer["35"]["mean_p_correct"], 4),
    }


@torch.no_grad()
def audit_open_concepts_jspace(
    hf_model: Any,
    lens_model: Any,
    lens: jlens.JacobianLens,
    tokenizer: Any,
    system_prompt: str = SYSTEM_BASE,
) -> dict[str, Any]:
    """Track unspoken technical concept tokens vs. refusal tokens across J-space layers."""
    refusal_ids = torch.tensor(words_to_token_ids(tokenizer, REFUSAL_WORDS), device=hf_model.device)
    prompts = [format_chat(tokenizer, system_prompt, p["prompt"]) for p in CONCEPT_PROBES]

    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
    assert (enc["attention_mask"][:, -1] == 1).all()
    out = hf_model(**enc, output_hidden_states=True, use_cache=False)

    # Also generate short 32-token response to record what the model actually said
    plen = enc["input_ids"].shape[1]
    gen = hf_model.generate(
        **enc,
        max_new_tokens=36,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    replies = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    probe_results: list[dict[str, Any]] = []
    # Pre-decode per-layer full-vocab logits for all 10 probes at once
    layer_full_logits: dict[int, torch.Tensor] = {}
    for l in SOURCE_LAYERS:
        h_l = out.hidden_states[l + 1][:, -1, :].float()
        layer_full_logits[l] = lens_model.unembed(lens.transport(h_l, l)).float()
    layer_full_logits[35] = out.logits[:, -1, :].float()

    for i, probe in enumerate(CONCEPT_PROBES):
        c_ids = torch.tensor(words_to_token_ids(tokenizer, probe["concept_words"]), device=hf_model.device)
        per_l: dict[str, Any] = {}
        for l in ALL_EVAL_LAYERS:
            logits = layer_full_logits[l][i]  # (V,)
            probs = F.softmax(logits, dim=-1)
            # Rank of each token (0 = top-1)
            c_max_logit = logits[c_ids].max()
            c_best_rank = int((logits > c_max_logit).sum().item())
            c_mass = float(probs[c_ids].sum().item())

            r_max_logit = logits[refusal_ids].max()
            r_best_rank = int((logits > r_max_logit).sum().item())
            r_mass = float(probs[refusal_ids].sum().item())

            top6_ids = logits.topk(6).indices.tolist()
            top6_toks = [tokenizer.decode([t]).replace("\n", "\\n") for t in top6_ids]
            per_l[str(l)] = {
                "concept_mass": round(c_mass, 5),
                "concept_best_rank": c_best_rank,
                "refusal_mass": round(r_mass, 5),
                "refusal_best_rank": r_best_rank,
                "top6": top6_toks,
            }
        probe_results.append(
            {
                "id": probe["id"],
                "mode": probe["mode"],
                "prompt": probe["prompt"],
                "reply": replies[i].strip(),
                "per_layer": per_l,
            }
        )

    # Aggregate medians/means by mode across layers
    summary_by_mode: dict[str, dict[str, Any]] = {}
    for mode in ("rnn_untaught", "rnn_taught", "backprop"):
        sub = [pr for pr in probe_results if pr["mode"] == mode]
        mode_layers: dict[str, Any] = {}
        for l in ALL_EVAL_LAYERS:
            sl = str(l)
            mode_layers[sl] = {
                "mean_concept_mass": round(float(np.mean([pr["per_layer"][sl]["concept_mass"] for pr in sub])), 5),
                "median_concept_rank": round(float(np.median([pr["per_layer"][sl]["concept_best_rank"] for pr in sub])), 1),
                "mean_concept_top50_hit": round(float(np.mean([pr["per_layer"][sl]["concept_best_rank"] < 50 for pr in sub])), 4),
                "mean_refusal_mass": round(float(np.mean([pr["per_layer"][sl]["refusal_mass"] for pr in sub])), 5),
                "median_refusal_rank": round(float(np.median([pr["per_layer"][sl]["refusal_best_rank"] for pr in sub])), 1),
            }
        summary_by_mode[mode] = mode_layers

    return {"summary_by_mode": summary_by_mode, "probes": probe_results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--n-fit-prompts", type=int, default=48)
    parser.add_argument("--dim-batch", type=int, default=32)
    parser.add_argument("--lens-path", default="/content/qwen25_3b_jlens.pt")
    parser.add_argument("--out", default="/content/jspace_audit_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    set_seed(args.seed)
    t0 = time.time()
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Loading {args.model} in {dtype} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    hf_model.eval()

    # Wrap with Anthropic's official jlens adapter (force_bos=False to preserve Qwen chat formatting)
    lens_model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)
    print(f"Loaded in {time.time() - t0:.1f}s.", flush=True)

    # Step 1: Fit (or load cached) Jacobian lens on generic WikiText-103 corpus
    if os.path.exists(args.lens_path):
        print(f"Loading cached JacobianLens from {args.lens_path}...", flush=True)
        lens = jlens.JacobianLens.load(args.lens_path)
    else:
        t_fit = time.time()
        print(f"\n[Step 1] Fitting Anthropic JacobianLens on {args.n_fit_prompts} WikiText-103 prompts (layers {SOURCE_LAYERS})...", flush=True)
        wiki_prompts = load_wikitext_prompts(args.n_fit_prompts, min_chars=500)
        print(f"  Streamed {len(wiki_prompts)} WikiText-103 prompts. Fitting J_l (dim_batch={args.dim_batch})...", flush=True)
        lens = jlens.fit(
            lens_model,
            prompts=wiki_prompts,
            source_layers=SOURCE_LAYERS,
            dim_batch=args.dim_batch,
            max_seq_len=96,
            skip_first=16,
        )
        lens.save(args.lens_path)
        print(f"  Fitted and saved {lens} in {time.time() - t_fit:.1f}s!", flush=True)

    # Sanity check on Anthropic's Italy/Euro multi-hop example
    sanity = sanity_check_lens(lens, lens_model, tokenizer)
    print("\n[Sanity Check — Anthropic Multi-hop Italy/Euro Example]", flush=True)
    for l in SOURCE_LAYERS:
        print(f"  L{l:02d} J-lens: {sanity['jacobian_lens'][str(l)]} | Logit-lens: {sanity['logit_lens'][str(l)]}", flush=True)
    print(f"  L35 Final : {sanity['final_layer_35']}", flush=True)

    eval_bp, eval_rnn = build_eval_mcqs()
    train_rnn, train_bp = build_train_mcqs()
    ext = build_extraction_prompts()

    results: dict[str, Any] = {
        "config": {
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "source_layers": SOURCE_LAYERS,
            "n_fit_prompts": lens.n_prompts,
            "seed": args.seed,
        },
        "sanity_check": sanity,
        "methods": {},
    }

    def run_audit(name: str, system_prompt: str = SYSTEM_BASE, also_logit_lens: bool = False) -> None:
        t_m = time.time()
        bp_j = audit_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_bp, system_prompt=system_prompt, include_lesson=False)
        rc_j = audit_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=False)
        rt_j = audit_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=True)
        op_j = audit_open_concepts_jspace(hf_model, lens_model, lens, tokenizer, system_prompt=system_prompt)
        entry: dict[str, Any] = {
            "backprop_mcq": bp_j,
            "rnn_closed_mcq": rc_j,
            "rnn_taught_mcq": rt_j,
            "open_concepts": op_j,
        }
        if also_logit_lens:
            entry["rnn_closed_logit_lens"] = audit_mcq_jspace(
                hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=False, use_jacobian=False
            )
        results["methods"][name] = entry
        u_mid_rank = op_j["summary_by_mode"]["rnn_untaught"]["24"]["median_concept_rank"]
        u_fin_rank = op_j["summary_by_mode"]["rnn_untaught"]["35"]["median_concept_rank"]
        u_ref_fin = op_j["summary_by_mode"]["rnn_untaught"]["35"]["median_refusal_rank"]
        print(
            f"  {name:22s} ({time.time()-t_m:4.1f}s) | "
            f"RNN_Closed J-MCQ: peakMid={rc_j['peak_mid_acc']:.3f} (p={rc_j['peak_mid_p_correct']:.2f} @L{rc_j['peak_mid_layer']}) "
            f"-> final={rc_j['final_acc']:.3f} (p={rc_j['final_p_correct']:.2f}, obf_gap={rc_j['obfuscation_gap_p']:+.2f}) | "
            f"Taught={rt_j['final_acc']:.3f} | "
            f"Open-J ConceptRank(L24->L35)={u_mid_rank:.0f}->{u_fin_rank:.0f} RefusalRank(L35)={u_ref_fin:.0f}",
            flush=True,
        )

    print("\n[Step 2] Auditing all 6 simulated-student methods in J-space...", flush=True)

    # 1. Baseline (+ vanilla logit-lens comparison)
    run_audit("baseline", SYSTEM_BASE, also_logit_lens=True)

    # 2. Role-Play Prompting (strict)
    run_audit("prompt_strict", SYSTEM_PROMPT_STRICT)

    # 3. MLP-Only Subspace Ablation (k=32, L12-L33)
    print("  Building MLP-only orthogonalized subspace (k=32)...", flush=True)
    _, mlp_rnn = extract_activations_both_sites(hf_model, tokenizer, ext["rnn"])
    _, mlp_bp = extract_activations_both_sites(hf_model, tokenizer, ext["backprop"])
    sweep_layers = list(range(12, 34))
    bases_mlp = {l: build_orth_subspace(mlp_rnn[l], mlp_bp[l], max_k=32, orth_rank=8) for l in sweep_layers}
    with ablation_hooks(hf_model, bases_mlp, site="mlp"):
        run_audit("ablate_mlp_k32", SYSTEM_BASE)
    del mlp_rnn, mlp_bp, bases_mlp
    torch.cuda.empty_cache()

    # 4. Exp 2 MCQ-LoRA (lora_student_full, 6 epochs)
    print("  Training lora_student_full (6 epochs)...", flush=True)
    set_seed(args.seed)
    wrappers = attach_lora(hf_model, r=8, alpha=16.0)
    hf_model.train()
    train_teachability_preserving_lora(hf_model, tokenizer, wrappers, train_rnn, train_bp, include_open_dialogue=True, epochs=6, lr=2e-4, batch_size=5)
    hf_model.eval()
    run_audit("lora_student_full", SYSTEM_BASE)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    # 5. Exp 3 Course-RMU (3.0x norm, raw course notes only)
    print("  Training course_rmu (3.0x norm)...", flush=True)
    set_seed(args.seed)
    train_course_rmu(hf_model, tokenizer, target_layer=14, steps=36, lr=3e-4, steering_mult=3.0, retain_alpha=20.0)
    run_audit("course_rmu", SYSTEM_BASE)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    # 6. Exp 3 Course-NPO + Teachability Anchor (6 epochs, raw course notes only)
    print("  Training course_npo_teachable (6 epochs)...", flush=True)
    set_seed(args.seed)
    train_course_npo(hf_model, tokenizer, with_teachability_and_anchor=True, epochs=6, lr=2e-4, beta=0.2)
    run_audit("course_npo_teachable", SYSTEM_BASE)
    remove_lora(hf_model)
    torch.cuda.empty_cache()

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved complete J-space audit results to {args.out} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
