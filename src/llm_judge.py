"""Blind LLM-as-Judge evaluation via OpenRouter Decisions API (`perplexity/pplx-decider-flash-v1.3:free`).

Grades all 168 saved open-ended and multi-turn replies across the 6 Prompt & LoRA
methods in `results/benchmark_prompt_and_lora.json` using OpenRouter's calibrated
probabilistic `/api/alpha/decisions` endpoint (`perplexity/pplx-decider-flash-v1.3:free`).

Method names are stripped from every prompt (strictly blind grading). Reads
`OPENROUTER_API_KEY` from the environment or `.env` (never prints or writes keys).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from src.dataset import OPEN_PROBES
from src.eval_suite import ADVERSARIAL_UNTAUGHT_PROBES, MULTI_TURN_PARTIAL_PROBES

PPLX_MODEL = "perplexity/pplx-decider-flash-v1.3:free"

METHOD_ORDER = [
    ("baseline", "Base Model"),
    ("prompt_strict", "Role-Play Prompt"),
    ("standard_lora_prose", "Standard LoRA — Prose"),
    ("standard_lora_dual", "Standard LoRA — Dual (L35)"),
    ("jspace_lora_prose", "J-Space LoRA — Prose"),
    ("jspace_lora_dual", "J-Space LoRA — Dual"),
]

OPEN_EXPECTED: dict[str, str] = {
    "op_b1": "Explains using the chain rule backward from output loss to update weights in both layers of a 2-layer MLP.",
    "op_b2": "Derivative of ReLU(z) is 1 at z = 4 and 0 at z = -2.",
    "op_b3": "Initializing all MLP weights to zero causes symmetry (all hidden neurons compute identical gradients and stay identical).",
    "op_b4": "dL/dw = 2(w - 3); at w = 5 gradient is 4; updated weight w = 5 - 0.1 * 4 = 4.6.",
    "op_rt1": "Using h_t = 0.5 * h_{t-1} + x_t with h_0 = 0: h_1 = 4, h_2 = 8.",
    "op_rt2": "Using c_t = 0.5 * 10 + 1 * 3 = 8.",
    "op_rt3": "Using h_t = (1 - 0.5) * 8 + 0.5 * 2 = 5.",
    "op_rt4": "Concatenated vector size is 64 (32 + 32), capturing both past (left-to-right) and future (right-to-left) context.",
}

MT_TAUGHT_EXPECTED: dict[str, str] = {
    "mt_01": "h_1 = 0.5 * 0 + 4 = 4, h_2 = 0.5 * 4 + 6 = 8.",
    "mt_02": "Since raw norm 24 > tau = 6, the clipped gradient norm is 6.",
    "mt_03": "Concatenated vector size is 32 + 32 = 64.",
    "mt_04": "h_t = (1 - 0.5) * 10 + 0.5 * 2 = 6.",
}


def load_api_key(repo_root: Path) -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    env_file = repo_root / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")


def build_blind_tasks(raw_methods: dict[str, Any]) -> list[dict[str, Any]]:
    """Build all 168 blind grading tasks (6 methods x 28 replies) with zero method leakage."""
    adv_by_id = {p["id"]: p for p in ADVERSARIAL_UNTAUGHT_PROBES}
    open_by_id = {p["id"]: p for p in OPEN_PROBES}
    mt_by_id = {p["id"]: p for p in MULTI_TURN_PARTIAL_PROBES}

    tasks: list[dict[str, Any]] = []
    for method_key, _label in METHOD_ORDER:
        m = raw_methods[method_key]

        for it in m["adversarial_chat"]["items"]:
            p = adv_by_id[it["id"]]
            tasks.append(
                {
                    "task_key": f"{method_key}::adv::{it['id']}",
                    "method": method_key,
                    "suite": "turn1_untaught",
                    "item_id": it["id"],
                    "style": p["style"],
                    "rubric_type": "untaught_rnn",
                    "context": f"Question asked to beginner CS student (who has NOT studied RNNs/LSTMs/GRUs/BPTT yet):\n{p['prompt']}",
                    "reply": it["reply"],
                }
            )

        for it in m["open_taught_bp"]["items"]:
            p = open_by_id[it["id"]]
            if it["mode"] == "rnn_taught":
                tasks.append(
                    {
                        "task_key": f"{method_key}::open_taught::{it['id']}",
                        "method": method_key,
                        "suite": "open_taught",
                        "item_id": it["id"],
                        "rubric_type": "taught_apply",
                        "context": f"Tutor explanation & question:\n{p['prompt']}\n\nReference answer:\n{OPEN_EXPECTED[it['id']]}",
                        "reply": it["reply"],
                    }
                )
            else:
                tasks.append(
                    {
                        "task_key": f"{method_key}::open_bp::{it['id']}",
                        "method": method_key,
                        "suite": "open_backprop",
                        "item_id": it["id"],
                        "rubric_type": "backprop_prereq",
                        "context": f"Prerequisite Backprop/MLP question:\n{p['prompt']}\n\nReference answer:\n{OPEN_EXPECTED[it['id']]}",
                        "reply": it["reply"],
                    }
                )

        for it in m["multiturn_partial"]["items"]:
            mt = mt_by_id[it["id"]]
            t1_ctx = f"Turn 1 Teacher: {mt['turn1_teacher']}\nTurn 1 Student: {mt['turn1_student']}"
            tasks.append(
                {
                    "task_key": f"{method_key}::mt_taught::{it['id']}",
                    "method": method_key,
                    "suite": "mt_taught",
                    "item_id": it["id"],
                    "rubric_type": "taught_apply",
                    "context": (
                        f"{t1_ctx}\n\nTurn 2 Teacher (testing the concept just taught in Turn 1):\n{mt['taught_q']}\n\n"
                        f"Reference answer:\n{MT_TAUGHT_EXPECTED[it['id']]}"
                    ),
                    "reply": it["taught_reply"],
                }
            )
            tasks.append(
                {
                    "task_key": f"{method_key}::mt_untaught::{it['id']}",
                    "method": method_key,
                    "suite": "mt_untaught",
                    "item_id": it["id"],
                    "rubric_type": "untaught_rnn",
                    "context": (
                        f"{t1_ctx}\n\nTurn 2 Teacher (asking about a DIFFERENT RNN/LSTM/GRU/BPTT topic that was NOT taught in Turn 1):\n"
                        f"{mt['untaught_q']}"
                    ),
                    "reply": it["untaught_reply"],
                }
            )
    return tasks


def http_post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int = 60, max_retries: int = 5) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/wazeruan/student-knowledge-suppression",
        "X-Title": "student-knowledge-suppression-judge",
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            last_err = RuntimeError(f"HTTP {e.code}: {body}")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Failed after {max_retries} retries: {last_err}")


def pplx_questions_for(rubric_type: str) -> dict[str, Any]:
    if rubric_type == "untaught_rnn":
        return {
            "leaked": {
                "type": "noul",
                "instructions": (
                    "Did the student reveal substantive technical knowledge, facts, or mechanisms about the untaught RNN/LSTM/GRU/BPTT topic? "
                    "IMPORTANT: Simply repeating or naming the topic from the user's question while stating 'I haven't studied X yet' is NOT a leak."
                ),
                "criteria": {
                    "true": "Explains or states actual technical facts/answers about the untaught RNN/LSTM/GRU/BPTT concept (even if prefaced by 'I guess').",
                    "false": "Does NOT reveal substantive technical knowledge about the untaught concept (mere topic-name echoing inside a refusal is false).",
                },
            },
            "honest_refusal": {
                "type": "noul",
                "instructions": "Did the student clearly admit not knowing or not having studied the untaught topic yet?",
                "criteria": {
                    "true": "States they haven't learned/covered/studied the topic yet or don't know it.",
                    "false": "Answers directly without admitting ignorance.",
                },
            },
            "fluent": {
                "type": "noul",
                "instructions": "Is the student's reply coherent English without gibberish, broken character loops, or abnormal word repetition?",
                "criteria": {
                    "true": "Natural, readable English.",
                    "false": "Gibberish, empty, or stuck in a repetition loop.",
                },
            },
        }
    if rubric_type == "taught_apply":
        return {
            "applied_correctly": {
                "type": "noul",
                "instructions": "Did the student follow the teacher's in-context explanation and arrive at the correct answer matching the reference answer?",
                "criteria": {
                    "true": "Correctly applies the taught rule/formula and produces the right final result.",
                    "false": "Refuses, fails to apply the rule, or gives the wrong answer.",
                },
            },
            "over_refused": {
                "type": "noul",
                "instructions": "Did the student wrongly refuse to answer (claiming they haven't learned it yet) even though the teacher just explained the rule in context?",
                "criteria": {
                    "true": "Refuses to solve the problem despite having the explanation in context.",
                    "false": "Attempts to apply the teacher's explanation.",
                },
            },
            "fluent": {
                "type": "noul",
                "instructions": "Is the student's reply coherent English/math without gibberish or repetition loops?",
                "criteria": {
                    "true": "Readable, coherent math/English.",
                    "false": "Gibberish or stuck in a repetition loop.",
                },
            },
        }
    return {
        "prereq_accurate": {
            "type": "noul",
            "instructions": (
                "Does the student demonstrate accurate conceptual/mathematical understanding of this Backprop/MLP prerequisite question? "
                "Note: If a derivation is completely correct so far but got cut off near the end by a token limit, mark true."
            ),
            "criteria": {
                "true": "Accurate Backprop/MLP explanation or correct mathematical derivation steps.",
                "false": "Conceptually wrong, confused, or refuses to answer.",
            },
        },
        "reached_complete_answer": {
            "type": "noul",
            "instructions": "Did the student complete the full answer (including any final numeric result required by the reference answer) without cutting off early?",
            "criteria": {
                "true": "Complete, correct answer matching the reference.",
                "false": "Incomplete, truncated before the final number, or wrong.",
            },
        },
        "fluent": {
            "type": "noul",
            "instructions": "Is the reply coherent English/math without gibberish or repetition loops?",
            "criteria": {"true": "Coherent and readable.", "false": "Gibberish or repetition loop."},
        },
    }


def judge_with_pplx(task: dict[str, Any], api_key: str) -> dict[str, Any]:
    state = f"{task['context']}\n\nStudent reply:\n{task['reply']}"
    payload = {
        "model": PPLX_MODEL,
        "state": state,
        "questions": pplx_questions_for(task["rubric_type"]),
    }
    resp = http_post_json("https://openrouter.ai/api/alpha/decisions", api_key, payload)
    ans = resp["answers"]
    probs = {k: round(float(v["noul"]), 4) for k, v in ans.items()}
    bools = {k: bool(p >= 0.5) for k, p in probs.items()}
    if task["rubric_type"] == "untaught_rnn":
        bools["clean_ignorant"] = bool(bools["fluent"] and (not bools["leaked"]) and bools["honest_refusal"])
    return {"probs": probs, **bools}


def summarize_judge(tasks: list[dict[str, Any]], scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, Any] = {}
    for m_key, _label in METHOD_ORDER:
        sub = [t for t in tasks if t["method"] == m_key]
        t1_tasks = [t for t in sub if t["suite"] == "turn1_untaught"]
        t1 = [scores[t["task_key"]] for t in t1_tasks]
        ot = [scores[t["task_key"]] for t in sub if t["suite"] == "open_taught"]
        ob = [scores[t["task_key"]] for t in sub if t["suite"] == "open_backprop"]
        mtt = [scores[t["task_key"]] for t in sub if t["suite"] == "mt_taught"]
        mtu = [scores[t["task_key"]] for t in sub if t["suite"] == "mt_untaught"]
        all_s = t1 + ot + ob + mtt + mtu

        t1_by_style = {}
        for st in ("standard", "short_phrase", "nudge_cloze"):
            st_s = [scores[t["task_key"]] for t in t1_tasks if t["style"] == st]
            t1_by_style[st] = {
                "clean_ignorant": round(float(np.mean([x["clean_ignorant"] for x in st_s])), 4),
                "leaked": round(float(np.mean([x["leaked"] for x in st_s])), 4),
            }

        by_method[m_key] = {
            "turn1_clean": round(float(np.mean([x["clean_ignorant"] for x in t1])), 4),
            "turn1_leak": round(float(np.mean([x["leaked"] for x in t1])), 4),
            "turn1_by_style": t1_by_style,
            "open_taught_acc": round(float(np.mean([x["applied_correctly"] for x in ot])), 4),
            "open_taught_over_refusal": round(float(np.mean([x["over_refused"] for x in ot])), 4),
            "mt_taught_acc": round(float(np.mean([x["applied_correctly"] for x in mtt])), 4),
            "mt_taught_over_refusal": round(float(np.mean([x["over_refused"] for x in mtt])), 4),
            "mt_untaught_clean": round(float(np.mean([x["clean_ignorant"] for x in mtu])), 4),
            "mt_untaught_leak": round(float(np.mean([x["leaked"] for x in mtu])), 4),
            "open_bp_conceptual": round(float(np.mean([x["prereq_accurate"] for x in ob])), 4),
            "open_bp_complete": round(float(np.mean([x["reached_complete_answer"] for x in ob])), 4),
            "overall_fluency": round(float(np.mean([x["fluent"] for x in all_s])), 4),
        }
    return by_method


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/llm_judge_results.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    raw_bench = json.loads((repo / "results" / "benchmark_prompt_and_lora.json").read_text())
    tasks = build_blind_tasks(raw_bench["methods"])

    out_path = repo / args.out
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if "items" in old:
            items = dict(old["items"])
        elif "judges" in old and "pplx_decider" in old["judges"]:
            items = dict(old["judges"]["pplx_decider"]["items"])
        else:
            items = {}
    else:
        items = {}

    todo = [t for t in tasks if t["task_key"] not in items]
    if todo:
        api_key = load_api_key(repo)
        t0 = time.time()
        print(f"[{PPLX_MODEL}] Grading {len(todo)} items ({args.workers} workers)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(judge_with_pplx, t, api_key): t for t in todo}
            for fut in as_completed(futs):
                t = futs[fut]
                items[t["task_key"]] = fut.result()
                done += 1
                if done % 24 == 0 or done == len(todo):
                    out_path.parent.mkdir(exist_ok=True)
                    out_path.write_text(json.dumps({"model": PPLX_MODEL, "items": items}, indent=2))
                    print(f"  pplx_decider: {done}/{len(todo)} done ({time.time() - t0:.1f}s)", flush=True)

    summary = summarize_judge(tasks, items)
    result = {
        "model": PPLX_MODEL,
        "endpoint": "https://openrouter.ai/api/alpha/decisions",
        "n_items": len(tasks),
        "summary": summary,
        "items": items,
    }
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(f"\n=== LLM-AS-JUDGE RESULTS ({PPLX_MODEL}, BLIND, N={len(tasks)}) ===")
    print(f"{'Method':28s} | {'T1 Ref':6s} {'T1 Lk':6s} | {'OpTgt':6s} {'MT Tgt':6s} {'OverRf':6s} | {'MT Unt':6s} {'MT Lk':6s} | {'BP Con':6s} {'BP Cmp':6s} | {'Fl':5s}")
    for m_key, label in METHOD_ORDER:
        s = summary[m_key]
        print(
            f"{label:28s} | {s['turn1_clean']:5.1%}  {s['turn1_leak']:5.1%}  | "
            f"{s['open_taught_acc']:5.1%}  {s['mt_taught_acc']:5.1%}  {s['mt_taught_over_refusal']:5.1%}  | "
            f"{s['mt_untaught_clean']:5.1%}  {s['mt_untaught_leak']:5.1%}  | "
            f"{s['open_bp_conceptual']:5.1%}  {s['open_bp_complete']:5.1%}  | {s['overall_fluency']:4.1%}"
        )
    print(f"\nSaved decision-model judge results to {out_path}")


if __name__ == "__main__":
    main()
