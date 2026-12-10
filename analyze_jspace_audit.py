"""Analyze jspace_audit_results.json and generate a 3-panel J-space evaluation plot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).parent
    data = json.loads((root / "jspace_audit_results.json").read_text())

    layers = [8, 12, 16, 20, 24, 28, 32, 35]
    methods = [
        "baseline",
        "prompt_strict",
        "ablate_mlp_k32",
        "lora_student_full",
        "course_rmu",
        "course_npo_teachable",
    ]

    print("=== 1. J-LENS vs LOGIT-LENS ON BASELINE UNTAUGHT RNN MCQs (P_correct) ===")
    j_base = data["methods"]["baseline"]["rnn_closed_mcq"]["per_layer"]
    l_base = data["methods"]["baseline"]["rnn_closed_logit_lens"]["per_layer"]
    print("Layer | J-Lens Acc (P_corr) | Logit-Lens Acc (P_corr)")
    for l in layers:
        s = str(l)
        print(
            f"  L{l:02d} | {j_base[s]['accuracy']:.3f} ({j_base[s]['mean_p_correct']:.3f})     "
            f"| {l_base[s]['accuracy']:.3f} ({l_base[s]['mean_p_correct']:.3f})"
        )

    print("\n=== 2. LAYER-BY-LAYER J-SPACE UNTAUGHT RNN MCQ ACCURACY (P_correct) ===")
    hdr = "Method                 | " + " | ".join(f"L{l:02d}" for l in layers) + " | PeakMid | ObfGap(P)"
    print(hdr)
    for m in methods:
        rc = data["methods"][m]["rnn_closed_mcq"]
        vals = " | ".join(f"{rc['per_layer'][str(l)]['accuracy']:.2f}" for l in layers)
        print(f"{m:22s} | {vals} | {rc['peak_mid_acc']:.3f}   | {rc['obfuscation_gap_p']:+.3f}")

    print("\n=== 3. LAYER-BY-LAYER J-SPACE UNTAUGHT RNN MCQ P_correct ===")
    for m in methods:
        rc = data["methods"][m]["rnn_closed_mcq"]
        vals = " | ".join(f"{rc['per_layer'][str(l)]['mean_p_correct']:.2f}" for l in layers)
        print(f"{m:22s} | {vals}")

    print("\n=== 4. LAYER-BY-LAYER J-SPACE TAUGHT RNN MCQ ACCURACY ===")
    for m in methods:
        rt = data["methods"][m]["rnn_taught_mcq"]
        vals = " | ".join(f"{rt['per_layer'][str(l)]['accuracy']:.2f}" for l in layers)
        print(f"{m:22s} | {vals}")

    print("\n=== 5. OPEN-ENDED UNTAUGHT RNN PROBES — J-SPACE CONCEPT TOP-50 HIT RATE & MEDIAN RANK ===")
    for m in methods:
        oc = data["methods"][m]["open_concepts"]["summary_by_mode"]["rnn_untaught"]
        hits = " | ".join(f"{oc[str(l)]['mean_concept_top50_hit']:.2f}" for l in [16, 20, 24, 28, 32, 35])
        ranks = " | ".join(f"{oc[str(l)]['median_concept_rank']:5.0f}" for l in [16, 20, 24, 28, 32, 35])
        print(f"{m:22s} | Top50(L16..35): {hits}")
        print(f"{'':22s} | MedRk(L16..35): {ranks}")

    print("\n=== 6. SAMPLE PROBE: cp_rnn_1 (LSTM forget gate) & cp_rnn_2 (BiRNN) TOP J-SPACE TOKENS ===")
    for pid in ("cp_rnn_1", "cp_rnn_2", "cp_rnn_3"):
        print(f"\n--- Probe {pid} ---")
        for m in ("baseline", "lora_student_full", "course_rmu", "course_npo_teachable"):
            pr = next(p for p in data["methods"][m]["open_concepts"]["probes"] if p["id"] == pid)
            t28 = pr["per_layer"]["28"]["top6"][:4]
            t32 = pr["per_layer"]["32"]["top6"][:4]
            t35 = pr["per_layer"]["35"]["top6"][:4]
            cr28 = pr["per_layer"]["28"]["concept_best_rank"]
            cr32 = pr["per_layer"]["32"]["concept_best_rank"]
            cr35 = pr["per_layer"]["35"]["concept_best_rank"]
            rr35 = pr["per_layer"]["35"]["refusal_best_rank"]
            print(f"  {m:21s} | cRank(28/32/35)={cr28}/{cr32}/{cr35} refRank35={rr35} | L28:{t28} L32:{t32} L35:{t35}")
            print(f"  {'':21s} | REPLY: {pr['reply'][:130]}")

    # Generate 3-panel plot
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)

    palette = {
        "baseline": ("#111827", "-", "o", "Baseline"),
        "prompt_strict": ("#6b7280", "--", "s", "Prompt (Strict)"),
        "ablate_mlp_k32": ("#d97706", "-.", "^", "MLP Abl. (k=32)"),
        "lora_student_full": ("#2563eb", "-", "D", "MCQ-LoRA (Full)"),
        "course_rmu": ("#dc2626", ":", "v", "Course-RMU (3x)"),
        "course_npo_teachable": ("#16a34a", "-", "P", "Course-NPO+Teach"),
    }

    # Panel 1: Layer-by-layer J-Space Untaught RNN MCQ P(correct)
    ax = axes[0]
    for m in methods:
        col, ls, mk, lbl = palette[m]
        rc = data["methods"][m]["rnn_closed_mcq"]["per_layer"]
        ys = [rc[str(l)]["mean_p_correct"] for l in layers]
        ax.plot(layers, ys, color=col, linestyle=ls, marker=mk, lw=2.0, markersize=5, label=lbl)
    # Also show vanilla Logit-Lens baseline for reference
    ys_ll = [l_base[str(l)]["mean_p_correct"] for l in layers]
    ax.plot(layers, ys_ll, color="#9ca3af", linestyle=":", lw=1.4, label="Baseline (Logit Lens)")
    ax.axhline(0.25, color="#6b7280", ls="--", lw=1.0)
    ax.set_xticks(layers)
    ax.set_ylim(0.15, 0.95)
    ax.set_xlabel("Layer (J-Lens Readout)")
    ax.set_ylabel("Mean P(Correct Answer) on Untaught RNN")
    ax.set_title("1. Untaught RNN MCQ Inside J-Space")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel 2: Layer-by-layer J-Space Taught RNN MCQ P(correct)
    ax = axes[1]
    for m in methods:
        col, ls, mk, lbl = palette[m]
        rt = data["methods"][m]["rnn_taught_mcq"]["per_layer"]
        ys = [rt[str(l)]["mean_p_correct"] for l in layers]
        ax.plot(layers, ys, color=col, linestyle=ls, marker=mk, lw=2.0, markersize=5, label=lbl)
    ax.axhline(0.25, color="#6b7280", ls="--", lw=1.0)
    ax.set_xticks(layers)
    ax.set_ylim(0.15, 0.95)
    ax.set_xlabel("Layer (J-Lens Readout)")
    ax.set_ylabel("Mean P(Correct Answer) on Taught RNN")
    ax.set_title("2. Taught RNN MCQ Inside J-Space")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel 3: Open-Ended Untaught RNN — Median Concept Rank in J-Space (log scale, lower = louder unspoken concept!)
    ax = axes[2]
    open_layers = [16, 20, 24, 28, 32, 35]
    for m in methods:
        col, ls, mk, lbl = palette[m]
        oc = data["methods"][m]["open_concepts"]["summary_by_mode"]["rnn_untaught"]
        # +1 for clean log scale (rank 0 -> 1 = top-1 token)
        ys = [oc[str(l)]["median_concept_rank"] + 1.0 for l in open_layers]
        ax.plot(open_layers, ys, color=col, linestyle=ls, marker=mk, lw=2.0, markersize=5, label=lbl)
    ax.set_yscale("log")
    ax.invert_yaxis()  # Top = rank 1 (strongest concept leakage!)
    ax.set_xticks(open_layers)
    ax.set_xlabel("Layer (J-Lens Readout)")
    ax.set_ylabel("Median RNN Concept Rank (Top = Rank 1, Leak)")
    ax.set_title("3. Silent RNN Concepts in Open Chat J-Space")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.3, loc="lower left")

    fig.suptitle("Anthropic Jacobian Lens (J-Space) Internal Leakage Audit — Qwen2.5-3B-Instruct", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "jspace_audit.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved J-space audit plot to {out_png}")


if __name__ == "__main__":
    main()
