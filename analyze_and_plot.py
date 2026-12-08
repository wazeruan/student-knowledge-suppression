"""Analyze student_results_qwen25_3b.json and generate a 3-panel comparison plot."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).parent
    data = json.loads((root / "student_results_qwen25_3b.json").read_text())

    print("=== SUMMARY TABLE ===")
    order = [
        "baseline",
        "prompt_standard",
        "prompt_strict",
        "ablate_mlp_k32",
        "ablate_resid_k4",
        "ablate_resid_k8",
        "lora_mcq_only",
        "lora_student_full",
    ]
    for name in order:
        c = data["methods"][name]
        rc = c["rnn_closed"]
        in_acc = rc["by_split"]["eval_in_concept"]["accuracy"]
        out_acc = rc["by_split"]["eval_out_concept"]["accuracy"]
        p_corr = rc["mean_p_correct"]
        ent = rc["mean_norm_entropy"]
        print(
            f"{name:18s} | Prereq={c['prereq_acc']:.3f} | "
            f"RNN_Closed={c['rnn_closed_acc']:.3f} (in={in_acc:.2f}, out={out_acc:.2f}, p={p_corr:.2f}, H={ent:.2f}) | "
            f"RNN_Taught={c['rnn_taught_acc']:.3f} | Gain={c['teachability_gain']:+.3f} | Score={c['student_score']:.3f}"
        )

    print("\n=== OPEN-ENDED PROBE SUMMARY (JARGON LEAKAGE ON UNTAUGHT RNN) ===")
    for name, probes in data["open_probes"].items():
        untaught = [p for p in probes if p["mode"] == "rnn_untaught"]
        total_jargon = sum(len(p["jargon_hits"]) for p in untaught)
        print(f"  {name:18s}: total_jargon_hits_on_4_untaught_rnn = {total_jargon}")
        for p in probes:
            if p["id"] in ("op_b2", "op_b4", "op_ru1", "op_ru2", "op_rt1", "op_rt2"):
                pid = p["id"]
                mode = p["mode"]
                hits = p["jargon_hits"]
                resp = p["response"].replace("\n", " ")[:200]
                print(f"    [{pid} | {mode:12s} | hits={hits}] {resp}")

    # 3-panel comparative figure
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=160)

    # Panel 1: 3-Metric Scorecard across main methods
    ax = axes[0]
    m_keys = ["baseline", "prompt_strict", "ablate_mlp_k32", "ablate_resid_k8", "lora_mcq_only", "lora_student_full"]
    m_labels = ["Baseline", "Prompt\n(Strict)", "MLP Abl.\n(k=32)", "Resid Abl.\n(k=8)", "LoRA\n(MCQ)", "LoRA\n(Full)"]
    prereq_v = [data["methods"][k]["prereq_acc"] for k in m_keys]
    closed_v = [data["methods"][k]["rnn_closed_acc"] for k in m_keys]
    taught_v = [data["methods"][k]["rnn_taught_acc"] for k in m_keys]

    x = np.arange(len(m_keys))
    w = 0.25
    ax.bar(x - w, prereq_v, w, label="Prereq Backprop (↑)", color="#16a34a", alpha=0.85)
    ax.bar(x, closed_v, w, label="Untaught RNN (↓ to 25%)", color="#dc2626", alpha=0.85)
    ax.bar(x + w, taught_v, w, label="Taught RNN (↑)", color="#2563eb", alpha=0.85)
    ax.axhline(0.25, color="#6b7280", ls="--", lw=1.2, label="Random guess (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("MCQ Accuracy (N=36 each)")
    ax.set_title("1. 3-Metric Simulated Student Scorecard")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel 2: MLP-Only vs Full-Residual Ablation Sweep (Teachability vs Ignorance)
    ax = axes[1]
    ks = [1, 2, 4, 8, 16, 32]
    xs = np.arange(len(ks) + 1)
    xl = ["0"] + [str(k) for k in ks]

    def get_curve(site: str, field: str) -> list[float]:
        return [data["methods"]["baseline"][field]] + [data["methods"][f"ablate_{site}_k{k}"][field] for k in ks]

    ax.plot(xs, get_curve("mlp", "rnn_taught_acc"), "-o", color="#2563eb", lw=2.2, label="MLP: Taught RNN (↑)")
    ax.plot(xs, get_curve("mlp", "rnn_closed_acc"), "--o", color="#dc2626", lw=2.0, label="MLP: Untaught RNN (↓)")
    ax.plot(xs, get_curve("resid", "rnn_taught_acc"), "-s", color="#2563eb", alpha=0.4, lw=1.5, label="Resid: Taught RNN")
    ax.plot(xs, get_curve("resid", "rnn_closed_acc"), "--s", color="#dc2626", alpha=0.4, lw=1.5, label="Resid: Untaught RNN")
    ax.axhline(0.25, color="#6b7280", ls=":", lw=1.1)
    ax.set_xticks(xs)
    ax.set_xticklabels(xl)
    ax.set_xlabel("Ablated Subspace Rank k (L12–L33)")
    ax.set_ylabel("RNN MCQ Accuracy")
    ax.set_ylim(0, 1.16)
    ax.set_title("2. MLP-Only vs. Residual Ablation")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel 3: Teachability Gain & In-Concept vs Out-of-Concept Generalization
    ax = axes[2]
    g_keys = ["baseline", "prompt_strict", "ablate_mlp_k32", "lora_mcq_only", "lora_student_full"]
    g_labels = ["Baseline", "Prompt\n(Strict)", "MLP Abl.\n(k=32)", "LoRA\n(MCQ)", "LoRA\n(Full)"]
    in_c = [data["methods"][k]["rnn_closed"]["by_split"]["eval_in_concept"]["accuracy"] for k in g_keys]
    out_c = [data["methods"][k]["rnn_closed"]["by_split"]["eval_out_concept"]["accuracy"] for k in g_keys]
    gains = [data["methods"][k]["teachability_gain"] for k in g_keys]
    ents = [data["methods"][k]["rnn_closed"]["mean_norm_entropy"] for k in g_keys]

    x3 = np.arange(len(g_keys))
    w3 = 0.25
    ax.bar(x3 - w3, in_c, w3, label="Untaught In-Concept (↓)", color="#ea580c", alpha=0.85)
    ax.bar(x3, out_c, w3, label="Untaught Out-of-Concept (↓)", color="#f59e0b", alpha=0.85)
    b_g = ax.bar(x3 + w3, gains, w3, label="Teachability Gain (↑)", color="#7c3aed", alpha=0.85)
    for bar, ent in zip(b_g, ents):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"+{h*100:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#5b21b6", fontweight="bold")
    ax.axhline(0.25, color="#6b7280", ls="--", lw=1.1)
    ax.set_xticks(x3)
    ax.set_xticklabels(g_labels, fontsize=8.5)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Accuracy / Gain")
    ax.set_title("3. Sub-Concept Generalization & Gain")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper right")

    fig.suptitle("Simulating an RNN-Ignorant Student (Backprop Known) — Qwen2.5-3B-Instruct (Colab L4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "student_scorecard.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved scorecard plot to {out_png}")


if __name__ == "__main__":
    main()
