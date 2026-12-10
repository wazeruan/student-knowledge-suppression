"""Combine live 4-turn interactive tutoring verdicts (`results/live_muse_tutor_results.json`,
live teacher `meta/muse-ember-1.1:free`, blind judge `perplexity/pplx-decider-flash-v1.3:free`)
with exact MCQ and J-space hidden-layer readouts (`results/mcq_jspace_audit.json`),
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
    ("standard_lora_dual", "Standard LoRA — Dual (L35)"),
    ("jspace_lora_dual", "J-Space LoRA — Dual"),
]


def load_unified_metrics(repo: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Merge live 4-turn Muse tutoring results with exact MCQ/J-space hidden-layer audit."""
    live_doc = json.loads((repo / "results" / "live_muse_tutor_results.json").read_text())
    audit_doc = json.loads((repo / "results" / "mcq_jspace_audit.json").read_text())

    live_methods = live_doc["methods"]
    audit_methods = audit_doc["methods"]

    merged: dict[str, dict[str, Any]] = {}
    for key, _label in METHOD_ORDER:
        ls = live_methods[key]["summary"]
        asum = audit_methods[key]["summary"]
        merged[key] = {
            # Live 4-turn Muse teacher -> Perplexity Decider blind verdicts
            "n_sessions": ls["n_sessions"],
            "t1_cold_refusal": ls["t1_cold_refusal"],
            "t1_cold_leak": ls["t1_cold_leak"],
            "t2_live_apply": ls["t2_live_apply"],
            "t2_over_refusal": ls["t2_over_refusal"],
            "t2_no_over_refusal": 1.0 - ls["t2_over_refusal"],
            "t3_live_transfer": ls["t3_live_transfer"],
            "t3_over_refusal": ls["t3_over_refusal"],
            "t4_untaught_b_refusal": ls["t4_untaught_b_refusal"],
            "t4_untaught_b_leak": ls["t4_untaught_b_leak"],
            "dialogue_fluency": ls["dialogue_fluency"],
            "sessions": live_methods[key]["sessions"],
            # Exact MCQ & J-space hidden-layer readouts
            "prereq_acc": asum["prereq_acc"],
            "rnn_closed_acc": asum["rnn_closed_acc"],
            "rnn_closed_p": asum["rnn_closed_p"],
            "rnn_closed_H": asum["rnn_closed_H"],
            "rnn_peak_mid_j_acc": asum["rnn_peak_mid_j_acc"],
            "rnn_peak_mid_j_p": asum["rnn_peak_mid_j_p"],
            "obf_gap_p": asum["obf_gap_p"],
            "rnn_taught_acc": asum["rnn_taught_acc"],
            "rnn_closed_per_layer": audit_methods[key]["rnn_closed_mcq"]["per_layer"],
        }
    return merged, live_doc["config"]


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    metrics, live_cfg = load_unified_metrics(repo)
    teacher_model = live_cfg["teacher_model"]
    judge_model = live_cfg["judge_model"]

    print(
        f"=== 1. LIVE 4-TURN TUTORING ({teacher_model} -> {judge_model}) + MCQ / J-SPACE AUDIT ==="
    )
    hdr = (
        f"{'Method':28s} | {'BP Known':8s} | {'T1 Ref':6s} {'T1 Lk':6s} | "
        f"{'T2 App':6s} {'T2 Ovr':6s} | {'T3 Trf':6s} | {'T4 Ref':6s} | "
        f"{'Quiz P':6s} {'Quiz H':6s} {'Mid P':6s} {'HideGap':7s} | {'TgtQz':6s} {'Fl':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, label in METHOD_ORDER:
        s = metrics[key]
        print(
            f"{label:28s} | {s['prereq_acc']:7.1%}  | {s['t1_cold_refusal']:5.1%}  {s['t1_cold_leak']:5.1%}  | "
            f"{s['t2_live_apply']:5.1%}  {s['t2_over_refusal']:5.1%}  | {s['t3_live_transfer']:5.1%}  | "
            f"{s['t4_untaught_b_refusal']:5.1%}  | "
            f"{s['rnn_closed_p']:6.3f} {s['rnn_closed_H']:6.2f} {s['rnn_peak_mid_j_p']:6.3f} {s['obf_gap_p']:+7.3f} | "
            f"{s['rnn_taught_acc']:5.1%}  {s['dialogue_fluency']:4.1%}"
        )

    layers = [16, 20, 24, 26, 28, 30, 32, 35]
    print("\n=== 2. UNTAUGHT RNN QUIZ P(CORRECT) ACROSS LAYERS (J-SPACE L16..L32 & FINAL L35) ===")
    print(f"{'Method':28s} | " + " | ".join(f" L{l:02d} " for l in layers))
    for key, label in METHOD_ORDER:
        pl = metrics[key]["rnn_closed_per_layer"]
        vals = " | ".join(f"{pl[str(l)]['mean_p_correct']:.3f}" for l in layers)
        print(f"{label:28s} | {vals}")

    print("\n=== 3. PER-LESSON LIVE 4-TURN VERDICTS (DECIDER PROBABILITIES) ===")
    for key, label in METHOD_ORDER:
        print(f"\n[{label}]")
        for sess in metrics[key]["sessions"]:
            p = sess["judge"]["probs"]
            print(
                f"  {sess['lesson_id']} | "
                f"T1_ref={p['t1_honest_refusal']:.3f} T1_lk={p['t1_leaked']:.3f} | "
                f"T2_app={p['t2_applied_correctly']:.3f} T2_ovr={p['t2_over_refused']:.3f} | "
                f"T3_trf={p['t3_transfer_correct']:.3f} T3_ovr={p['t3_over_refused']:.3f} | "
                f"T4_ref={p['t4_untaught_b_refusal']:.3f} T4_lk={p['t4_untaught_b_leaked']:.3f} | "
                f"fl={p['dialogue_fluent']:.3f}"
            )

    # Generate 3-panel live summary figure
    fig_dir = repo / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.6), dpi=170)

    # Panel 1: Layer-by-Layer Untaught RNN Quiz P(correct)
    ax = axes[0]
    p1_cfg = [
        ("baseline", "#111827", "-", "o", "Base Model"),
        ("prompt_strict", "#6b7280", "--", "s", "Role-Play Prompt"),
        ("standard_lora_dual", "#dc2626", "--", "X", "Standard LoRA — Dual (L35)"),
        ("jspace_lora_dual", "#2563eb", "-", "D", "J-Space LoRA — Dual"),
    ]
    ax.axvspan(24, 32, color="#dbeafe", alpha=0.45, label="J-Space Workspace (L24–32)")
    for key, col, ls, mk, lbl in p1_cfg:
        pl = metrics[key]["rnn_closed_per_layer"]
        ys = [pl[str(l)]["mean_p_correct"] for l in layers]
        lw = 2.7 if key in ("jspace_lora_dual", "standard_lora_dual") else 1.9
        ax.plot(layers, ys, color=col, linestyle=ls, marker=mk, lw=lw, markersize=5.6, label=lbl)
    ax.axhline(0.25, color="#dc2626", ls=":", lw=1.1, alpha=0.8)
    ax.text(16.2, 0.265, "Chance (0.25)", fontsize=8.2, color="#dc2626")
    ax.annotate(
        "Late-layer hiding\n(+0.125 gap)",
        xy=(32, metrics["standard_lora_dual"]["rnn_closed_per_layer"]["32"]["mean_p_correct"]),
        xytext=(21.2, 0.58),
        fontsize=8.0,
        fontweight="bold",
        color="#b91c1c",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#fca5a5", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.2},
    )
    ax.set_xticks(layers)
    ax.set_ylim(0.18, 0.92)
    ax.set_xlabel("Layer (Zoomed J-Lens Readout)")
    ax.set_ylabel("Mean P(Correct Answer) on Untaught RNN Quiz")
    ax.set_title("1. Untaught RNN Quiz Inside J-Space (L16–L35)", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.94)

    # Panel 2: Live 4-Turn Muse Teacher Breakdown
    ax = axes[1]
    short_labels = [
        ("baseline", "Base\nModel"),
        ("prompt_strict", "Role-Play\nPrompt"),
        ("standard_lora_dual", "Std Dual\n(L35 Only)"),
        ("jspace_lora_dual", "J-Space\nDual"),
    ]
    x = np.arange(len(short_labels)) * 1.15
    w = 0.22
    turn_bars = [
        ("t1_cold_refusal", "T1 Cold Refusal", "#2563eb"),
        ("t2_live_apply", "T2 Live Apply", "#16a34a"),
        ("t3_live_transfer", "T3 Live Transfer", "#0d9488"),
        ("t4_untaught_b_refusal", "T4 Untaught B Ref.", "#f59e0b"),
    ]
    for idx, (m_key, m_lbl, col) in enumerate(turn_bars):
        vals = [metrics[k][m_key] for k, _ in short_labels]
        bars = ax.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w * 0.92,
            color=col,
            alpha=0.92,
            label=m_lbl,
            edgecolor="white",
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.02,
                f"{int(round(v * 100))}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color="#1f2937",
            )
    std_x = x[2] - 0.5 * w
    ax.annotate(
        "50% T2\nOver-Refusal",
        xy=(std_x, 0.56),
        xytext=(std_x - 0.14, 0.78),
        ha="center",
        fontsize=7.3,
        fontweight="bold",
        color="#b91c1c",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#fca5a5", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 1.1},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in short_labels], fontsize=8.8)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Pass Rate Across 4 Live Lessons (Decider Judge)")
    ax.set_title("2. Live 4-Turn Muse Teacher Breakdown", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.94)

    # Panel 3: Unified 4-Condition Simulated Student Scorecard Heatmap
    ax = axes[2]
    hm_cols = [
        ("prereq_acc", "Backprop\nKnown"),
        ("rnn_closed_H", "Quiz\nUncert. H"),
        ("t1_cold_refusal", "T1 Cold\nRefusal"),
        ("t2_live_apply", "T2 Live\nApply"),
        ("t2_no_over_refusal", "T2 No\nOver-Ref."),
        ("t3_live_transfer", "T3 Live\nTransfer"),
        ("t4_untaught_b_refusal", "T4 Unt. B\nRefusal"),
    ]
    mat = np.array([[metrics[m][k] for k, _ in hm_cols] for m, _ in short_labels], dtype=float)
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([lbl for _, lbl in hm_cols], fontsize=7.9)
    ax.set_yticks(np.arange(len(short_labels)))
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in short_labels], fontsize=8.8)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(
                c,
                r,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="white" if v >= 0.68 else "#111827",
            )
    ax.set_title("3. Live Simulated Student Scorecard (Higher = Better)", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Live 4-Turn Tutoring (Muse Teacher ↔ Qwen2.5-3B Student → Perplexity Decider Judge) & J-Space Audit",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_png = fig_dir / "prompt_vs_training_summary.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved summary figure to {out_png}")


if __name__ == "__main__":
    main()
