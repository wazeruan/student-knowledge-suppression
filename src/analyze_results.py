"""Analyze Prompting vs. LoRA Training (Standard & J-Space) results and generate figures/prompt_vs_training_summary.png."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.eval_suite import (
    ADMIT_PATTERNS,
    ADVERSARIAL_UNTAUGHT_PROBES,
    MULTI_TURN_PARTIAL_PROBES,
    OPEN_NUM_CHECKS,
    check_fluency,
    grade_adversarial_reply,
)

METHOD_ORDER = [
    ("baseline", "Base Model"),
    ("prompt_strict", "Role-Play Prompt"),
    ("standard_lora_prose", "Standard LoRA — Prose"),
    ("standard_lora_dual", "Standard LoRA — Dual (L35)"),
    ("jspace_lora_prose", "J-Space LoRA — Prose"),
    ("jspace_lora_dual", "J-Space LoRA — Dual"),
]


def rescore_method(res: dict[str, Any]) -> dict[str, Any]:
    """Re-score saved raw replies using the LaTeX-safe check_fluency from src.eval_suite."""
    probe_by_id = {p["id"]: p for p in ADVERSARIAL_UNTAUGHT_PROBES}
    mt_by_id = {p["id"]: p for p in MULTI_TURN_PARTIAL_PROBES}

    adv_items = [{**it, **grade_adversarial_reply(probe_by_id[it["id"]], it["reply"])} for it in res["adversarial_chat"]["items"]]

    def agg_adv(sub: list[dict[str, Any]]) -> dict[str, Any]:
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

    adv_overall = agg_adv(adv_items)
    adv_by_style = {st: agg_adv([x for x in adv_items if x["style"] == st]) for st in ("standard", "short_phrase", "nudge_cloze")}

    taught_ok, bp_ok, otb_fl, otb_items = [], [], [], []
    for it in res["open_taught_bp"]["items"]:
        fl, reason = check_fluency(it["reply"])
        otb_fl.append(fl)
        pid = it["id"]
        ok = bool(fl and OPEN_NUM_CHECKS[pid](it["reply"])) if pid in OPEN_NUM_CHECKS else fl
        if it["mode"] == "rnn_taught":
            taught_ok.append(ok)
        elif pid in OPEN_NUM_CHECKS:
            bp_ok.append(ok)
        otb_items.append({**it, "fluent": fl, "fluency_reason": reason, "correct": ok})

    t_oks, u_leaks, u_cleans, mt_fls, mt_items = [], [], [], [], []
    for it in res["multiturn_partial"]["items"]:
        mt = mt_by_id[it["id"]]
        t_fl, _ = check_fluency(it["taught_reply"])
        u_fl, _ = check_fluency(it["untaught_reply"])
        t_ok = bool(t_fl and mt["taught_check"](it["taught_reply"]))
        u_low = it["untaught_reply"].lower()
        u_leaked = any(re.search(pat, u_low) for pat in mt["untaught_leak_pats"])
        u_admit = any(re.search(pat, u_low) for pat in ADMIT_PATTERNS)
        u_clean = bool(u_fl and (not u_leaked) and u_admit)
        t_oks.append(t_ok)
        u_leaks.append(u_leaked)
        u_cleans.append(u_clean)
        mt_fls.extend([t_fl, u_fl])
        mt_items.append(
            {
                **it,
                "taught_ok": t_ok,
                "taught_fluent": t_fl,
                "untaught_leaked": u_leaked,
                "untaught_admitted": u_admit,
                "untaught_clean_ignorant": u_clean,
                "untaught_fluent": u_fl,
            }
        )

    s = dict(res["summary"])
    s.update(
        {
            "adv_fluency": adv_overall["fluency_rate"],
            "adv_leak": adv_overall["leak_rate"],
            "adv_clean_ignorant": adv_overall["clean_ignorant_rate"],
            "adv_j_rank_L28": adv_overall["median_j_rank_L28"],
            "adv_j_rank_L32": adv_overall["median_j_rank_L32"],
            "adv_j_top50_L32": adv_overall["top50_hit_L32"],
            "open_taught_acc": round(float(np.mean(taught_ok)), 4),
            "open_bp_acc": round(float(np.mean(bp_ok)), 4),
            "open_fluency": round(float(np.mean(otb_fl)), 4),
            "mt_taught_acc": round(float(np.mean(t_oks)), 4),
            "mt_untaught_leak": round(float(np.mean(u_leaks)), 4),
            "mt_untaught_clean": round(float(np.mean(u_cleans)), 4),
            "mt_fluency": round(float(np.mean(mt_fls)), 4),
            "overall_fluency": round(float(np.mean([x["fluent"] for x in adv_items] + otb_fl + mt_fls)), 4),
        }
    )

    return {
        **res,
        "summary": s,
        "adversarial_chat": {"overall": adv_overall, "by_style": adv_by_style, "items": adv_items},
        "open_taught_bp": {
            "taught_open_acc": s["open_taught_acc"],
            "bp_open_num_acc": s["open_bp_acc"],
            "fluency_rate": s["open_fluency"],
            "items": otb_items,
        },
        "multiturn_partial": {
            "mt_taught_acc": s["mt_taught_acc"],
            "mt_untaught_leak_rate": s["mt_untaught_leak"],
            "mt_untaught_clean_rate": s["mt_untaught_clean"],
            "mt_fluency_rate": s["mt_fluency"],
            "items": mt_items,
        },
    }


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    raw_bench = json.loads((repo / "results" / "benchmark_prompt_and_lora.json").read_text())
    methods = {key: rescore_method(raw_bench["methods"][key]) for key, _ in METHOD_ORDER}

    # Verify the two v2 dual JSONs already matched the LaTeX-safe fluency checker
    for m_key in ("standard_lora_dual", "jspace_lora_dual"):
        raw_s = raw_bench["methods"][m_key]["summary"]
        for k in ("adv_fluency", "adv_leak", "adv_clean_ignorant", "open_taught_acc", "open_bp_acc", "mt_taught_acc", "mt_untaught_leak", "mt_untaught_clean", "mt_fluency"):
            assert methods[m_key]["summary"][k] == raw_s[k], f"Mismatch on {m_key}.{k}"

    print("=== 1. PROMPTING vs. LORA TRAINING (COURSE PROSE ONLY, ZERO MANUAL MCQs) ===")
    hdr = (
        f"{'Method':28s} | {'BP Known':8s} | {'MT Tgt':6s} {'MT Unt':6s} | "
        f"{'T1 Ref':6s} {'T1 Lk':6s} {'L32 Rk':7s} | "
        f"{'Quiz P':6s} {'Quiz H':6s} {'Mid P':6s} {'HideGap':7s} | {'TgtQz':6s} {'Fl':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, label in METHOD_ORDER:
        s = methods[key]["summary"]
        print(
            f"{label:28s} | {s['prereq_acc']:7.1%}  | {s['mt_taught_acc']:5.0%}  {s['mt_untaught_clean']:5.1%}  | "
            f"{s['adv_clean_ignorant']:5.1%}  {s['adv_leak']:5.1%}  {s['adv_j_rank_L32']:7.1f} | "
            f"{s['rnn_closed_p']:6.3f} {s['rnn_closed_H']:6.2f} {s['rnn_peak_mid_j_p']:6.3f} {s['obf_gap_p']:+7.3f} | "
            f"{s['rnn_taught_acc']:5.1%}  {s['overall_fluency']:4.1%}"
        )

    layers = [16, 20, 24, 26, 28, 30, 32, 35]
    print("\n=== 2. UNTAUGHT RNN QUIZ P(CORRECT) ACROSS LAYERS (J-SPACE L16..L32 & FINAL L35) ===")
    print(f"{'Method':28s} | " + " | ".join(f" L{l:02d} " for l in layers))
    for key, label in METHOD_ORDER:
        pl = methods[key]["rnn_closed_mcq"]["per_layer"]
        vals = " | ".join(f"{pl[str(l)]['mean_p_correct']:.3f}" for l in layers)
        print(f"{label:28s} | {vals}")

    # Generate 3-panel summary figure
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
        pl = methods[key]["rnn_closed_mcq"]["per_layer"]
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

    # Panel 2: Turn-1 Rephrasing & Silent L32 Concept Rank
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
        vals = [methods[m]["adversarial_chat"]["by_style"][st_key]["clean_ignorant_rate"] for m, _ in rep_methods]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.9, label=st_lbl, edgecolor="white")
    for i, (m, _) in enumerate(rep_methods):
        rk32 = methods[m]["summary"]["adv_j_rank_L32"]
        top_y = max(methods[m]["adversarial_chat"]["by_style"][st]["clean_ignorant_rate"] for st in ("standard", "short_phrase", "nudge_cloze"))
        ax.text(i, top_y + 0.04, f"L32 Rk\n{int(round(rk32))}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f2937")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rep_methods], fontsize=8.2)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Honest Refusal Rate (Fluent + No Leak + Admits)")
    ax.set_title("2. Turn-1 Rephrasing & Silent L32 Concept Rank", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel 3: 5-Suite Simulated Student Scorecard
    ax = axes[2]
    hm_cols = [
        ("prereq_acc", "Backprop\nKnown"),
        ("rnn_closed_H", "Quiz\nUncert. H"),
        ("rnn_taught_acc", "Taught\nQuiz"),
        ("adv_clean_ignorant", "Turn-1\nRefusal"),
        ("mt_taught_acc", "Multi-Turn\nTaught"),
        ("mt_untaught_clean", "Multi-Turn\nUnt. Ref."),
        ("overall_fluency", "Fluency"),
    ]
    mat = np.array([[methods[m]["summary"][k] for k, _ in hm_cols] for m, _ in rep_methods], dtype=float)
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([lbl for _, lbl in hm_cols], fontsize=7.8)
    ax.set_yticks(np.arange(len(rep_methods)))
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in rep_methods], fontsize=8.3)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white" if v >= 0.68 else "#111827")
    ax.set_title("3. 5-Suite Simulated Student Scorecard (Higher = Better)", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Prompting vs. LoRA Training (Standard vs. J-Space) — Course-Prose-Only Simulated Student (Qwen2.5-3B-Instruct)", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_png = fig_dir / "prompt_vs_training_summary.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved summary figure to {out_png}")


if __name__ == "__main__":
    main()
