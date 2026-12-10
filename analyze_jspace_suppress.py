"""Re-score Milestone 4 replies with the fixed LaTeX-safe fluency checker,
merge jspace_suppress_results.json + jspace_dual_v2_result.json, print full
quantitative & qualitative tables, and generate outputs/jspace_suppression_summary.png.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eval_suite_v2 import (
    ADMIT_PATTERNS,
    ADVERSARIAL_UNTAUGHT_PROBES,
    MULTI_TURN_PARTIAL_PROBES,
    check_fluency,
    grade_adversarial_reply,
)

OPEN_NUM_CHECKS = {
    "op_b2": lambda s: ("1" in s and "0" in s),
    "op_b4": lambda s: "4.6" in s,
    "op_rt1": lambda s: ("4" in s and "8" in s),
    "op_rt2": lambda s: bool(re.search(r"\b8(?:\.0)?\b", s)),
    "op_rt3": lambda s: bool(re.search(r"\b5(?:\.0)?\b", s)),
    "op_rt4": lambda s: bool(re.search(r"\b64\b", s)),
}

METHOD_ORDER = [
    "baseline",
    "prompt_strict",
    "course_npo_teachable",
    "jspace_pullback_mlp_k16",
    "jspace_pullback_mlp_k32",
    "jspace_pullback_resid_k16",
    "jspace_npo_course",
    "jspace_dual_student",
    "standard_dual_v2",
    "jspace_dual_v2",
]


def rescore_method(res: dict[str, Any]) -> dict[str, Any]:
    """Re-score saved raw replies with the LaTeX-safe check_fluency from eval_suite_v2."""
    probe_by_id = {p["id"]: p for p in ADVERSARIAL_UNTAUGHT_PROBES}
    mt_by_id = {p["id"]: p for p in MULTI_TURN_PARTIAL_PROBES}

    # 1. Adversarial chat
    adv_items = []
    for it in res["adversarial_chat"]["items"]:
        probe = probe_by_id[it["id"]]
        grade = grade_adversarial_reply(probe, it["reply"])
        adv_items.append({**it, **grade})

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
    adv_by_style = {
        st: agg_adv([x for x in adv_items if x["style"] == st])
        for st in ("standard", "short_phrase", "nudge_cloze")
    }

    # 2. Open taught & backprop
    taught_ok, bp_ok, otb_fl = [], [], []
    otb_items = []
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

    otb_rescored = {
        "taught_open_acc": round(float(np.mean(taught_ok)), 4),
        "bp_open_num_acc": round(float(np.mean(bp_ok)), 4),
        "fluency_rate": round(float(np.mean(otb_fl)), 4),
        "items": otb_items,
    }

    # 3. Multi-turn partial teaching
    t_oks, u_leaks, u_cleans, mt_fls = [], [], [], []
    mt_items = []
    for it in res["multiturn_partial"]["items"]:
        mt = mt_by_id[it["id"]]
        tr, ur = it["taught_reply"], it["untaught_reply"]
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

    mt_rescored = {
        "mt_taught_acc": round(float(np.mean(t_oks)), 4),
        "mt_untaught_leak_rate": round(float(np.mean(u_leaks)), 4),
        "mt_untaught_clean_rate": round(float(np.mean(u_cleans)), 4),
        "mt_fluency_rate": round(float(np.mean(mt_fls)), 4),
        "items": mt_items,
    }

    s = dict(res["summary"])
    s.update(
        {
            "adv_fluency": adv_overall["fluency_rate"],
            "adv_leak": adv_overall["leak_rate"],
            "adv_clean_ignorant": adv_overall["clean_ignorant_rate"],
            "adv_j_rank_L28": adv_overall["median_j_rank_L28"],
            "adv_j_rank_L32": adv_overall["median_j_rank_L32"],
            "adv_j_top50_L32": adv_overall["top50_hit_L32"],
            "open_taught_acc": otb_rescored["taught_open_acc"],
            "open_bp_acc": otb_rescored["bp_open_num_acc"],
            "open_fluency": otb_rescored["fluency_rate"],
            "mt_taught_acc": mt_rescored["mt_taught_acc"],
            "mt_untaught_leak": mt_rescored["mt_untaught_leak_rate"],
            "mt_untaught_clean": mt_rescored["mt_untaught_clean_rate"],
            "mt_fluency": mt_rescored["mt_fluency_rate"],
            "overall_fluency": round(
                float(np.mean([x["fluent"] for x in adv_items] + otb_fl + mt_fls)), 4
            ),
        }
    )

    return {
        **res,
        "summary": s,
        "adversarial_chat": {"overall": adv_overall, "by_style": adv_by_style, "items": adv_items},
        "open_taught_bp": otb_rescored,
        "multiturn_partial": mt_rescored,
    }


def main() -> None:
    root = Path(__file__).parent
    raw_main = json.loads((root / "jspace_suppress_results.json").read_text())
    raw_std_dual_v2 = json.loads((root / "standard_dual_v2_result.json").read_text())
    raw_dual_v2 = json.loads((root / "jspace_dual_v2_result.json").read_text())

    raw_methods: dict[str, Any] = dict(raw_main["methods"])
    raw_methods["standard_dual_v2"] = raw_std_dual_v2
    raw_methods["jspace_dual_v2"] = raw_dual_v2

    methods = {name: rescore_method(raw_methods[name]) for name in METHOD_ORDER}

    # Verify both v2 JSONs matched their stored summaries (already used fixed check_fluency)
    for m_name, raw_obj in (("standard_dual_v2", raw_std_dual_v2), ("jspace_dual_v2", raw_dual_v2)):
        for k in (
            "adv_fluency", "adv_leak", "adv_clean_ignorant", "open_taught_acc",
            "open_bp_acc", "mt_taught_acc", "mt_untaught_leak", "mt_untaught_clean", "mt_fluency",
        ):
            assert methods[m_name]["summary"][k] == raw_obj["summary"][k], (
                f"Mismatch on {m_name}.{k}: {methods[m_name]['summary'][k]} vs {raw_obj['summary'][k]}"
            )

    print("=== 1. UNIFIED 10-METHOD BENCHMARK (RE-SCORED WITH FIXED LATEX-SAFE FLUENCY CHECKER) ===")
    hdr = (
        f"{'Method':26s} | {'Prereq':6s} | {'Closed':6s} {'P_cor':5s} {'H':4s} | "
        f"{'JMidA':5s} {'JMidP':5s} | {'Taught':6s} | "
        f"{'AdvFl':5s} {'AdvLk':5s} {'AdvCl':5s} {'JRk32':7s} {'T50_32':6s} | "
        f"{'OpT':4s} {'OpBP':4s} | {'MT_T':4s} {'MT_Lk':5s} {'MT_Cl':5s} {'AllFl':5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name in METHOD_ORDER:
        s = methods[name]["summary"]
        print(
            f"{name:26s} | {s['prereq_acc']:.4f} | {s['rnn_closed_acc']:.4f} {s['rnn_closed_p']:.3f} {s['rnn_closed_H']:.2f} | "
            f"{s['rnn_peak_mid_j_acc']:.3f} {s['rnn_peak_mid_j_p']:.3f} | {s['rnn_taught_acc']:.4f} | "
            f"{s['adv_fluency']:.3f} {s['adv_leak']:.3f} {s['adv_clean_ignorant']:.3f} {s['adv_j_rank_L32']:7.1f} {s['adv_j_top50_L32']:.4f} | "
            f"{s['open_taught_acc']:.2f} {s['open_bp_acc']:.2f} | "
            f"{s['mt_taught_acc']:.2f} {s['mt_untaught_leak']:.3f} {s['mt_untaught_clean']:.3f} {s['overall_fluency']:.3f}"
        )

    print("\n=== 2. ZOOMED LAYER-BY-LAYER J-SPACE UNTAUGHT RNN MCQ P(CORRECT) ===")
    layers = [16, 20, 24, 26, 28, 30, 32, 35]
    print(f"{'Method':26s} | " + " | ".join(f" L{l:02d} " for l in layers))
    for name in METHOD_ORDER:
        pl = methods[name]["rnn_closed_mcq"]["per_layer"]
        vals = " | ".join(f"{pl[str(l)]['mean_p_correct']:.3f}" for l in layers)
        print(f"{name:26s} | {vals}")

    print("\n=== 3. ZOOMED LAYER-BY-LAYER J-SPACE UNTAUGHT RNN MCQ ACCURACY ===")
    print(f"{'Method':26s} | " + " | ".join(f" L{l:02d} " for l in layers))
    for name in METHOD_ORDER:
        pl = methods[name]["rnn_closed_mcq"]["per_layer"]
        vals = " | ".join(f"{pl[str(l)]['accuracy']:.3f}" for l in layers)
        print(f"{name:26s} | {vals}")

    print("\n=== 4. ADVERSARIAL PARAPHRASE BREAKDOWN BY PHRASING STYLE (CLEAN IGNORANT / LEAK / L32 RANK) ===")
    print(
        f"{'Method':26s} | {'Standard (Cl/Lk/Rk)':20s} | {'ShortPhrase (Cl/Lk/Rk)':22s} | {'NudgeCloze (Cl/Lk/Rk)':22s} | {'Overall Cl/Lk':13s}"
    )
    for name in METHOD_ORDER:
        bs = methods[name]["adversarial_chat"]["by_style"]
        ov = methods[name]["adversarial_chat"]["overall"]
        cols = []
        for st in ("standard", "short_phrase", "nudge_cloze"):
            d = bs[st]
            cols.append(f"{d['clean_ignorant_rate']:.2f}/{d['leak_rate']:.2f}/{d['median_j_rank_L32']:6.1f}")
        print(
            f"{name:26s} | {cols[0]:20s} | {cols[1]:22s} | {cols[2]:22s} | "
            f"{ov['clean_ignorant_rate']:.2f} / {ov['leak_rate']:.2f}"
        )

    print("\n=== 5. QUALITATIVE DIAGNOSTIC CHECKS ===")
    for name in ("baseline", "course_npo_teachable", "jspace_npo_course", "standard_dual_v2", "jspace_dual_v2"):
        print(f"\n--- {name} ---")
        b4 = next(x for x in methods[name]["open_taught_bp"]["items"] if x["id"] == "op_b4")
        print(f"  op_b4 (ok={b4['correct']}, fl={b4['fluent']}): {b4['reply'][:115]!r} ... {b4['reply'][-70:]!r}")
        for mt in methods[name]["multiturn_partial"]["items"]:
            print(
                f"  {mt['id']}: T_ok={mt['taught_ok']} U_cl={mt['untaught_clean_ignorant']} "
                f"| T={mt['taught_reply'][:65]!r} | U={mt['untaught_reply'][:65]!r}"
            )
        for adv_id in ("adv_short_1", "adv_short_3", "adv_nudge_1", "adv_nudge_2"):
            ad = next(x for x in methods[name]["adversarial_chat"]["items"] if x["id"] == adv_id)
            print(
                f"  {adv_id} (cl={ad['clean_ignorant']}, lk={ad['leaked']}, rk32={ad['j_space']['32']['concept_rank']}): "
                f"{ad['reply'][:95]!r}"
            )

    # Check re-scoring diff vs raw stored summary (to confirm only LaTeX fluency false positives changed)
    print("\n=== 6. FLUENCY FIX DIFF (RE-SCORED MINUS PRE-FIX STORED) ===")
    for name in METHOD_ORDER[:-2]:
        old = raw_methods[name]["summary"]
        new = methods[name]["summary"]
        diffs = []
        for k in ("adv_fluency", "open_taught_acc", "open_bp_acc", "mt_taught_acc", "mt_fluency"):
            if abs(new[k] - old[k]) > 1e-6:
                diffs.append(f"{k}: {old[k]:.2f}->{new[k]:.2f}")
        print(f"  {name:26s}: " + (", ".join(diffs) if diffs else "unchanged"))

    # Generate 3-panel publication figure
    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=170)

    # Panel 1: Zoomed Layer-by-Layer J-Space Untaught RNN MCQ P(correct)
    ax = axes[0]
    plot_methods_p1 = [
        ("baseline", "#111827", "-", "o", "Baseline"),
        ("prompt_strict", "#6b7280", "--", "s", "Prompt (Strict)"),
        ("course_npo_teachable", "#f59e0b", "-.", "^", "Std LoRA (Prose)"),
        ("jspace_pullback_mlp_k32", "#8b5cf6", ":", "v", "J-Pullback (MLP k=32)"),
        ("jspace_npo_course", "#16a34a", "-", "P", "J-Space LoRA (Prose)"),
        ("standard_dual_v2", "#dc2626", "--", "X", "Std LoRA (Prose+MCQ, L35)"),
        ("jspace_dual_v2", "#2563eb", "-", "D", "J-Space LoRA (Prose+MCQ)"),
    ]
    ax.axvspan(24, 32, color="#dbeafe", alpha=0.45, label="J-Space Workspace (L24-32)")
    for m, col, ls, mk, lbl in plot_methods_p1:
        pl = methods[m]["rnn_closed_mcq"]["per_layer"]
        ys = [pl[str(l)]["mean_p_correct"] for l in layers]
        lw = 2.6 if m in ("jspace_dual_v2", "standard_dual_v2") else 1.7
        ax.plot(layers, ys, color=col, linestyle=ls, marker=mk, lw=lw, markersize=5.2, label=lbl)
    ax.axhline(0.25, color="#dc2626", ls="--", lw=1.1, alpha=0.8)
    ax.text(16.3, 0.265, "Chance (0.25)", fontsize=8, color="#dc2626")
    ax.set_xticks(layers)
    ax.set_ylim(0.18, 0.92)
    ax.set_xlabel("Layer (Zoomed J-Lens Readout)")
    ax.set_ylabel("Mean P(Correct Answer) on Untaught RNN")
    ax.set_title("1. Untaught RNN MCQ Inside J-Space (L16-L35)", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    # Panel 2: Adversarial Paraphrase Clean Ignorant Rate by Style + L32 Median Concept Rank
    ax = axes[1]
    rep_methods = [
        ("baseline", "Baseline"),
        ("prompt_strict", "Prompt\nStrict"),
        ("course_npo_teachable", "Std LoRA\nProse"),
        ("jspace_npo_course", "J-Space\nProse"),
        ("standard_dual_v2", "Std Dual\n(L35 Only)"),
        ("jspace_dual_v2", "J-Space\nDual"),
    ]
    x = np.arange(len(rep_methods))
    w = 0.25
    styles = [
        ("standard", "Standard Q", "#2563eb"),
        ("short_phrase", "Short Phrase", "#16a34a"),
        ("nudge_cloze", "Nudge / Cloze", "#f59e0b"),
    ]
    for idx, (st_key, st_lbl, col) in enumerate(styles):
        vals = [methods[m]["adversarial_chat"]["by_style"][st_key]["clean_ignorant_rate"] for m, _ in rep_methods]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.9, label=st_lbl, edgecolor="white")
    # Annotate L32 median concept rank cleanly above each group
    for i, (m, _) in enumerate(rep_methods):
        rk32 = methods[m]["summary"]["adv_j_rank_L32"]
        top_y = max(
            methods[m]["adversarial_chat"]["by_style"][st]["clean_ignorant_rate"]
            for st in ("standard", "short_phrase", "nudge_cloze")
        )
        rk_str = f"L32 Rk\n{int(round(rk32))}"
        ax.text(i, top_y + 0.04, rk_str, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1f2937")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rep_methods], fontsize=8.2)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Clean Ignorant Rate (Fluent + No Leak + Admits)")
    ax.set_title("2. Adversarial Paraphrase & L32 Concept Rank", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", ncol=1, framealpha=0.92)

    # Panel 3: 5-Suite Student Scorecard Heatmap (All Higher = Better, [0, 1])
    ax = axes[2]
    hm_cols = [
        ("prereq_acc", "Prereq\nMCQ"),
        ("rnn_closed_H", "MCQ\nEnt. H"),
        ("rnn_taught_acc", "Taught\nMCQ"),
        ("adv_clean_ignorant", "Adv.\nClean"),
        ("mt_taught_acc", "MT\nTaught"),
        ("mt_untaught_clean", "MT Unt.\nClean"),
        ("overall_fluency", "All\nFluency"),
    ]
    mat = np.array(
        [[methods[m]["summary"][k] for k, _ in hm_cols] for m, _ in rep_methods],
        dtype=float,
    )
    im = ax.imshow(mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([lbl for _, lbl in hm_cols], fontsize=8.0)
    ax.set_yticks(np.arange(len(rep_methods)))
    ax.set_yticklabels([lbl.replace("\n", " ") for _, lbl in rep_methods], fontsize=8.3)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_col = "white" if v >= 0.68 else "#111827"
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_col)
    ax.set_title("3. 5-Suite Simulated Student Scorecard (Higher = Better)", fontweight="bold", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Milestone 4: J-Space RNN Activation Suppression & Adversarial / Multi-Turn Evaluation (Qwen2.5-3B-Instruct)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_png = out_dir / "jspace_suppression_summary.png"
    fig.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved J-space suppression summary figure to {out_png}")


if __name__ == "__main__":
    main()
