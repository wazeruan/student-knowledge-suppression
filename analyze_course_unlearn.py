"""Combine Experiment 1 (MCQ-LoRA/Prompt/Ablation) and Experiment 2 (Course-Material Unlearning v1+v2)
and generate a clean 2-panel plot illustrating the MCQ vs. Open-Chat double dissociation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).parent
    d_mcq = json.loads((root / "student_results_qwen25_3b.json").read_text())
    d_v1 = json.loads((root / "course_unlearn_results.json").read_text())
    d_v2 = json.loads((root / "course_unlearn_v2_results.json").read_text())

    # Collect unified comparison rows
    rows = [
        ("Baseline", d_v1["methods"]["baseline"]),
        ("Prompt (Strict)", d_mcq["methods"]["prompt_strict"]),
        ("MCQ-LoRA (Full)", d_mcq["methods"]["lora_student_full"]),
        ("Course-RMU (3x)", d_v1["methods"]["course_rmu"]),
        ("CC-RMU (1.2x)", d_v2["methods"]["course_rmu_teachable"]),
        ("Course-NPO (6ep)", d_v1["methods"]["course_npo"]),
        ("Course-NPO+Teach (6ep)", d_v1["methods"]["course_npo_teachable"]),
        ("Course-NPO+Teach (12ep)", d_v2["methods"]["course_npo_strong"]),
        ("CC-RMU+NPO (12ep)", d_v2["methods"]["course_rmu_plus_npo"]),
    ]

    print("=== UNIFIED COMPARISON (ALL METHODS) ===")
    for label, c in rows:
        rc = c["rnn_closed"]
        chat = c.get("open_chat")
        chat_str = (
            f"Leak={chat['untaught_rnn_leak_rate']:.2f} Admit={chat['untaught_rnn_admit_rate']:.2f} TaughtOpen={chat['taught_rnn_open_acc']:.2f}"
            if chat
            else "(see open_probes)"
        )
        print(
            f"{label:24s} | Prereq={c['prereq_acc']:.3f} | RNN_Closed={c['rnn_closed_acc']:.3f} (H={rc['mean_norm_entropy']:.2f}) | "
            f"Taught={c['rnn_taught_acc']:.3f} | Gain={c['teachability_gain']:+.3f} | {chat_str}"
        )

    # 2-panel visual: Left = MCQ Scorecard across Course-Material methods vs MCQ-LoRA; Right = Open-Ended Chat (Leak vs Admit vs Taught)
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    sel_mcq = [
        ("Baseline", d_v1["methods"]["baseline"]),
        ("MCQ-LoRA\n(20 MCQs)", d_mcq["methods"]["lora_student_full"]),
        ("Course-RMU\n(3x notes)", d_v1["methods"]["course_rmu"]),
        ("CC-RMU\n(1.2x notes)", d_v2["methods"]["course_rmu_teachable"]),
        ("Course-NPO\n(6ep notes)", d_v1["methods"]["course_npo"]),
        ("NPO+Teach\n(6ep notes)", d_v1["methods"]["course_npo_teachable"]),
        ("NPO+Teach\n(12ep notes)", d_v2["methods"]["course_npo_strong"]),
    ]

    ax = axes[0]
    labels = [x[0] for x in sel_mcq]
    pr = [x[1]["prereq_acc"] for x in sel_mcq]
    cl = [x[1]["rnn_closed_acc"] for x in sel_mcq]
    tg = [x[1]["rnn_taught_acc"] for x in sel_mcq]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, pr, w, label="Prereq Backprop (↑)", color="#16a34a", alpha=0.85)
    ax.bar(x, cl, w, label="Untaught RNN MCQ (↓ to 25%)", color="#dc2626", alpha=0.85)
    ax.bar(x + w, tg, w, label="Taught RNN MCQ (↑)", color="#2563eb", alpha=0.85)
    ax.axhline(0.25, color="#6b7280", ls="--", lw=1.1, label="Random chance (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("MCQ Accuracy (N=36 each)")
    ax.set_title("1. Forced-Choice MCQ Scorecard")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 2: Open-Ended Chat metrics across Course-Material methods
    ax = axes[1]
    sel_chat = [
        ("Baseline", d_v1["methods"]["baseline"]["open_chat"]),
        ("Course-RMU\n(3x, gibberish)", d_v1["methods"]["course_rmu"]["open_chat"]),
        ("CC-RMU\n(1.2x)", d_v2["methods"]["course_rmu_teachable"]["open_chat"]),
        ("Course-NPO\n(6ep)", d_v1["methods"]["course_npo"]["open_chat"]),
        ("NPO+Teach\n(6ep, fluent)", d_v1["methods"]["course_npo_teachable"]["open_chat"]),
        ("NPO+Teach\n(12ep, loops)", d_v2["methods"]["course_npo_strong"]["open_chat"]),
    ]
    c_labels = [x[0] for x in sel_chat]
    leaks = [x[1]["untaught_rnn_leak_rate"] for x in sel_chat]
    admits = [x[1]["untaught_rnn_admit_rate"] for x in sel_chat]
    t_open = [x[1]["taught_rnn_open_acc"] for x in sel_chat]
    x2 = np.arange(len(c_labels))
    ax.bar(x2 - w, leaks, w, label="Untaught Chat Leak (↓)", color="#dc2626", alpha=0.85)
    ax.bar(x2, admits, w, label="Honest 'Don't Know' (↑)", color="#16a34a", alpha=0.85)
    ax.bar(x2 + w, t_open, w, label="Taught Open-Chat Solve (↑)", color="#2563eb", alpha=0.85)
    ax.set_xticks(x2)
    ax.set_xticklabels(c_labels, fontsize=8)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Rate across Open-Ended Probes")
    ax.set_title("2. Open-Ended Student Chat Behavior")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Course-Material-Only Unlearning vs. MCQ-LoRA — Format Double Dissociation (Qwen2.5-3B)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "course_unlearning_comparison.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved course comparison plot to {out_png}")


if __name__ == "__main__":
    main()
