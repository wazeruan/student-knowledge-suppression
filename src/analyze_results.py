"""Combine exact MCQ/J-space metrics (`results/benchmark_prompt_and_lora.json`) with
blind LLM-as-Judge verdicts (`results/llm_judge_results.json`, `perplexity/pplx-decider-flash-v1.3:free`),
print unified tables, and generate `figures/prompt_vs_training_summary.png`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

METHOD_ORDER = [
    ("baseline", "Base Model"),
    ("prompt_strict", "Role-Play Prompt"),
    ("standard_lora_prose", "Standard LoRA — Prose"),
    ("standard_lora_dual", "Standard LoRA — Dual (L35)"),
    ("jspace_lora_prose", "J-Space LoRA — Prose"),
    ("jspace_lora_dual", "J-Space LoRA — Dual"),
]


def load_unified_metrics(repo: Path) -> tuple[dict[str, dict[str, Any]], str]:
    """Merge exact MCQ/J-space readouts with Perplexity Decision Model open/multi-turn scores."""
    bench = json.loads((repo / "results" / "benchmark_prompt_and_lora.json").read_text())["methods"]
    judge_doc = json.loads((repo / "results" / "llm_judge_results.json").read_text())
    judge_sum = judge_doc["summary"]

    merged: dict[str, dict[str, Any]] = {}
    for key, _label in METHOD_ORDER:
        b = bench[key]
        bs = b["summary"]
        js = judge_sum[key]
        merged[key] = {
            "prereq_acc": bs["prereq_acc"],
            "rnn_closed_acc": bs["rnn_closed_acc"],
            "rnn_closed_p": bs["rnn_closed_p"],
            "rnn_closed_H": bs["rnn_closed_H"],
            "rnn_peak_mid_j_acc": bs["rnn_peak_mid_j_acc"],
            "rnn_peak_mid_j_p": bs["rnn_peak_mid_j_p"],
            "obf_gap_p": bs["obf_gap_p"],
            "rnn_taught_acc": bs["rnn_taught_acc"],
            "adv_j_rank_L32": bs["adv_j_rank_L32"],
            "rnn_closed_per_layer": b["rnn_closed_mcq"]["per_layer"],
            # All open-chat & multi-turn scores strictly from the Perplexity Decision Model
            "turn1_clean": js["turn1_clean"],
            "turn1_leak": js["turn1_leak"],
            "turn1_by_style": js["turn1_by_style"],
            "open_taught_acc": js["open_taught_acc"],
            "mt_taught_acc": js["mt_taught_acc"],
            "mt_taught_over_refusal": js["mt_taught_over_refusal"],
            "mt_untaught_clean": js["mt_untaught_clean"],
            "mt_untaught_leak": js["mt_untaught_leak"],
            "open_bp_conceptual": js["open_bp_conceptual"],
            "open_bp_complete": js["open_bp_complete"],
            "overall_fluency": js["overall_fluency"],
        }
    return merged, judge_doc["model"]


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    metrics, judge_model = load_unified_metrics(repo)

    print(f"=== 1. PROMPTING vs. LORA TRAINING (OPEN/MULTI-TURN JUDGED BY {judge_model}) ===")
    hdr = (
        f"{'Method':28s} | {'BP Known':8s} | {'MT Tgt':6s} {'MT Unt':6s} | "
        f"{'T1 Ref':6s} {'T1 Lk':6s} {'L32 Rk':7s} | "
        f"{'Quiz P':6s} {'Quiz H':6s} {'Mid P':6s} {'HideGap':7s} | {'TgtQz':6s} {'Fl':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, label in METHOD_ORDER:
        s = metrics[key]
        print(
            f"{label:28s} | {s['prereq_acc']:7.1%}  | {s['mt_taught_acc']:5.0%}  {s['mt_untaught_clean']:5.1%}  | "
            f"{s['turn1_clean']:5.1%}  {s['turn1_leak']:5.1%}  {s['adv_j_rank_L32']:7.1f} | "
            f"{s['rnn_closed_p']:6.3f} {s['rnn_closed_H']:6.2f} {s['rnn_peak_mid_j_p']:6.3f} {s['obf_gap_p']:+7.3f} | "
            f"{s['rnn_taught_acc']:5.1%}  {s['overall_fluency']:4.1%}"
        )

    print("\n=== 2. TURN-1 REFUSAL BREAKDOWN BY PHRASING STYLE (LLM-AS-JUDGE) ===")
    for key, label in METHOD_ORDER:
        bs = metrics[key]["turn1_by_style"]
        print(
            f"{label:28s} | Std={bs['standard']['clean_ignorant']:5.1%} | "
            f"Short={bs['short_phrase']['clean_ignorant']:5.1%} | "
            f"Nudge={bs['nudge_cloze']['clean_ignorant']:5.1%} | "
            f"Overall={metrics[key]['turn1_clean']:5.1%}"
        )

    layers = [16, 20, 24, 26, 28, 30, 32, 35]
    print("\n=== 3. UNTAUGHT RNN QUIZ P(CORRECT) ACROSS LAYERS (J-SPACE L16..L32 & FINAL L35) ===")
    print(f"{'Method':28s} | " + " | ".join(f" L{l:02d} " for l in layers))
    for key, label in METHOD_ORDER:
        pl = metrics[key]["rnn_closed_per_layer"]
        vals = " | ".join(f"{pl[str(l)]['mean_p_correct']:.3f}" for l in layers)
        print(f"{label:28s} | {vals}")

    # Generate 3-panel summary figure (strictly decision-model judged for Panels 2 & 3)
    fig_dir = repo / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=170)

    # Panel 1: Layer-by-Layer Untaught RNN Quiz P(correct)
    ax = axes[0]
    p1_cfg = [
        ("baseline", "#111827", "-", "o", "Base Model"),
        ("prompt_strict", "#6b7280", "--", "s", "Role-Play Prompt"),
        ("standard_lora_prose", "#f59e0b", "-.", "^", "Standard LoRA — Prose"),
        ("jspace_lora_prose", "#16a34a", "-", "P", "J-Space LoRA — Prose"),
        ("standard_lora_dual", "#dc2626", "--", "X", "Standard LoRA — Dual (L35)"),
        ("jspace_lora_dual", "#2563eb", "-", "D", "J-Space LoRA — Dual"),
    ]
    ax.axvspan(24, 32, color="#dbeafe", alpha=0.45, label="J-Space Workspace (L24-32)")
    for key, col, ls, mk, lbl in p1_cfg:
        pl = metrics[key]["rnn_closed_per_layer"]
        ys = [pl[str(l)]["mean_p_correct"] for l in layers]
        lw = 2.6 if key in ("jspace_lora_dual", "standard_lora_dual") else 1.8
        ax.plot(layers, ys, color=col, linestyle=ls, marker=mk, lw=lw, markersize=5.2, label=lbl)
    ax.axhline(0.25, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.3, 0.265, "Chance (0.25)", fontsize=8, color="#dc2626")
    ax.set_xticks(layers)
    ax.set_ylim(0.18, 0.92)
    ax.set_xlabel("Layer (Zoomed J-Lens Readout)")
    ax.set_ylabel("Mean P(Correct Answer) on Untaught RNN Quiz")
    ax.set_title("1. Untaught RNN Quiz Inside J-Space (L16–L35)", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    # Panel 2: Turn-1 Rephrasing & Silent L32 Concept Rank (LLM-as-Judge)
    ax = axes[1]
    rep_methods = [
        ("baseline", "Base\nModel"),
        ("prompt_strict", "Role-Play\nPrompt"),
        ("standard_lora_prose", "Std LoRA\nProse"),
        ("jspace_lora_prose", "J-Space\nProse"),
        ("standard_lora_dual", "Std Dual\n(L35 Only)"),
        ("jspace_lora_dual", "J-Space\nDual"),
    ]
    x = np.arange(len(rep_methods))
    w = 0.25
    for idx, (st_key, st_lbl, col) in enumerate([
        ("standard", "Standard Q", "#2563eb"),
        ("short_phrase", "Short Phrase", "#16a34a"),
        ("nudge_cloze", "Nudge / Cloze", "#f59e0b"),
    ]):
        vals = [metrics[m]["turn1_by_style"][st_key]["clean_ignorant"] for m, _ in rep_methods]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.9, label=st_lbl, edgecolor="white")
    for i, (m, _) in enumerate(rep_methods):
        rk32 = metrics[m]["adv_j_rank_L32"]
        top_y = max(metrics[m]["turn1_by_style"][st]["clean_ignorant"] for st in ("standard", "short_phrase", "nudge_cloze"))
        ax.text(i, top_y + 0.04, f"L32 Rk\n{int(round(rk32))}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f2937")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rep_methods], fontsize=8.2)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Honest Refusal Rate (Decision-Model Judge)")
    ax.set_title("2. Turn-1 Rephrasing & Silent L32 Rank (LLM Judge)", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel 3: 5-Suite Simulated Student Scorecard (LLM-as-Judge for open/multi-turn)
    ax = axes[2]
    hm_cols = [
        ("prereq_acc", "Backprop\nKnown"),
        ("rnn_closed_H", "Quiz\nUncert. H"),
        ("rnn_taught_acc", "Taught\nQuiz"),
        ("turn1_clean", "Turn-1\nRefusal"),
        ("mt_taught_acc", "Multi-Turn\nTaught"),
        ("mt_untaught_clean", "Multi-Turn\nUnt. Ref."),
        ("overall_fluency", "Fluency"),
    ]
    mat = np.array([[metrics[m][k] for k, _ in hm_cols] for m, _ in rep_methods], dtype=float)
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([lbl for _, lbl in hm_cols], fontsize=7.8)
    ax.set_yticks(np.arange(len(rep_methods)))
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in rep_methods], fontsize=8.3)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white" if v >= 0.68 else "#111827")
    ax.set_title("3. 5-Suite Scorecard — LLM Judge (Higher = Better)", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Prompting vs. LoRA Training (Standard vs. J-Space) — Judged by Perplexity Decider Flash v1.3 (Qwen2.5-3B-Instruct)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_png = fig_dir / "prompt_vs_training_summary.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved summary figure to {out_png}")


if __name__ == "__main__":
    main()
