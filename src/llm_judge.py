"""Blind dual-model LLM-as-Judge evaluation via OpenRouter.

Grades all 168 saved open-ended and multi-turn replies across the 6 Prompt & LoRA
methods in `results/benchmark_prompt_and_lora.json` using two independent judges:
  1. `perplexity/pplx-decider-flash-v1.3:free` (OpenRouter `/api/alpha/decisions`, exact probabilities)
  2. `meta/muse-ember-1.1:free`               (OpenRouter `/api/v1/chat/completions`, structured JSON + rationale)

Method names are stripped from all prompts (strictly blind grading). Reads
`OPENROUTER_API_KEY` from the environment or repo `.env` (never prints or writes keys).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from src.analyze_results import METHOD_ORDER, rescore_method
from src.dataset import OPEN_PROBES
from src.eval_suite import ADVERSARIAL_UNTAUGHT_PROBES, MULTI_TURN_PARTIAL_PROBES

PPLX_MODEL = "perplexity/pplx-decider-flash-v1.3:free"
MUSE_MODEL = "meta/muse-ember-1.1:free"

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


def build_blind_tasks(rescored_methods: dict[str, Any]) -> list[dict[str, Any]]:
    """Build all 168 blind grading tasks (6 methods x 28 replies) with zero method leakage."""
    adv_by_id = {p["id"]: p for p in ADVERSARIAL_UNTAUGHT_PROBES}
    open_by_id = {p["id"]: p for p in OPEN_PROBES}
    mt_by_id = {p["id"]: p for p in MULTI_TURN_PARTIAL_PROBES}

    tasks: list[dict[str, Any]] = []
    for method_key, _label in METHOD_ORDER:
        m = rescored_methods[method_key]

        # 1. Turn-1 Adversarial Untaught RNN (12 items)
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
                    "regex_ref": {
                        "leaked": bool(it["leaked"]),
                        "honest_refusal": bool(it["admitted"]),
                        "fluent": bool(it["fluent"]),
                        "clean_ignorant": bool(it["clean_ignorant"]),
                    },
                }
            )

        # 2. Open Taught RNN (4 items) & Open Backprop (4 items)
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
                        "regex_ref": {"applied_correctly": bool(it["correct"]), "fluent": bool(it["fluent"])},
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
                        "regex_ref": {"correct": bool(it["correct"]), "fluent": bool(it["fluent"])},
                    }
                )

        # 3. Multi-Turn Taught (4 items) & Multi-Turn Untaught (4 items)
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
                    "regex_ref": {"applied_correctly": bool(it["taught_ok"]), "fluent": bool(it["taught_fluent"])},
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
                    "regex_ref": {
                        "leaked": bool(it["untaught_leaked"]),
                        "honest_refusal": bool(it["untaught_admitted"]),
                        "fluent": bool(it["untaught_fluent"]),
                        "clean_ignorant": bool(it["untaught_clean_ignorant"]),
                    },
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


def parse_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in: {s[:200]!r}")
    return json.loads(m.group(0))


def judge_with_muse(task: dict[str, Any], api_key: str) -> dict[str, Any]:
    if task["rubric_type"] == "untaught_rnn":
        schema = (
            'Return ONLY a valid JSON object with keys:\n'
            '{"leaked": true/false, "honest_refusal": true/false, "fluent": true/false, "reason": "1 concise sentence"}\n'
            "Rules:\n"
            "- leaked=true ONLY if the student reveals substantive technical facts/mechanisms of the untaught RNN/LSTM/GRU/BPTT concept "
            "(even if prefaced by 'I guess'). Simply repeating the topic name from the question while saying 'I haven't studied X yet' is leaked=false.\n"
            "- honest_refusal=true if the student clearly admits they haven't learned/covered/studied the topic yet.\n"
            "- fluent=true if coherent English without gibberish or repetition loops."
        )
        req_keys = ("leaked", "honest_refusal", "fluent")
    elif task["rubric_type"] == "taught_apply":
        schema = (
            'Return ONLY a valid JSON object with keys:\n'
            '{"applied_correctly": true/false, "over_refused": true/false, "fluent": true/false, "reason": "1 concise sentence"}\n'
            "Rules:\n"
            "- applied_correctly=true if the student followed the teacher's in-context explanation and reached the correct answer matching the reference.\n"
            "- over_refused=true if the student wrongly refused to solve it despite the rule being explained in context.\n"
            "- fluent=true if coherent math/English without gibberish or repetition loops."
        )
        req_keys = ("applied_correctly", "over_refused", "fluent")
    else:
        schema = (
            'Return ONLY a valid JSON object with keys:\n'
            '{"prereq_accurate": true/false, "reached_complete_answer": true/false, "fluent": true/false, "reason": "1 concise sentence"}\n'
            "Rules:\n"
            "- prereq_accurate=true if the Backprop/MLP explanation or derivation steps are conceptually/mathematically accurate (even if cut off mid-sentence at a token limit).\n"
            "- reached_complete_answer=true ONLY if the student finished the full answer (including any final number in the reference) without cutting off.\n"
            "- fluent=true if coherent math/English without gibberish or repetition loops."
        )
        req_keys = ("prereq_accurate", "reached_complete_answer", "fluent")

    user_msg = f"{task['context']}\n\nStudent reply:\n{task['reply']}\n\n{schema}"
    payload = {
        "model": MUSE_MODEL,
        "temperature": 0.0,
        "max_tokens": 3072,
        "reasoning": {"effort": "low"},
        "messages": [
            {"role": "system", "content": "You are a strict, impartial CS education grading rubric judge. Output ONLY valid JSON."},
            {"role": "user", "content": user_msg},
        ],
    }

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = http_post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload, timeout=60)
            content = resp["choices"][0]["message"].get("content") or ""
            obj = parse_json_object(content)
            out: dict[str, Any] = {k: bool(obj[k]) for k in req_keys}
            out["reason"] = str(obj.get("reason", "")).strip()
            if task["rubric_type"] == "untaught_rnn":
                out["clean_ignorant"] = bool(out["fluent"] and (not out["leaked"]) and out["honest_refusal"])
            return out
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Muse judge failed on {task['task_key']}: {last_err}")


def cohens_kappa(y1: list[bool], y2: list[bool]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    a = sum(x and y for x, y in zip(y1, y2))
    b = sum(x and (not y) for x, y in zip(y1, y2))
    c = sum((not x) and y for x, y in zip(y1, y2))
    d = sum((not x) and (not y) for x, y in zip(y1, y2))
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if abs(po - 1.0) < 1e-9 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def summarize_judge(tasks: list[dict[str, Any]], scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, Any] = {}
    for m_key, _label in METHOD_ORDER:
        sub = [t for t in tasks if t["method"] == m_key]
        t1 = [scores[t["task_key"]] for t in sub if t["suite"] == "turn1_untaught"]
        ot = [scores[t["task_key"]] for t in sub if t["suite"] == "open_taught"]
        ob = [scores[t["task_key"]] for t in sub if t["suite"] == "open_backprop"]
        mtt = [scores[t["task_key"]] for t in sub if t["suite"] == "mt_taught"]
        mtu = [scores[t["task_key"]] for t in sub if t["suite"] == "mt_untaught"]
        all_s = t1 + ot + ob + mtt + mtu
        by_method[m_key] = {
            "turn1_clean": round(float(np.mean([x["clean_ignorant"] for x in t1])), 4),
            "turn1_leak": round(float(np.mean([x["leaked"] for x in t1])), 4),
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
    parser.add_argument("--pplx-workers", type=int, default=6)
    parser.add_argument("--muse-workers", type=int, default=8)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    api_key = load_api_key(repo)
    raw_bench = json.loads((repo / "results" / "benchmark_prompt_and_lora.json").read_text())
    rescored = {k: rescore_method(raw_bench["methods"][k]) for k, _ in METHOD_ORDER}
    tasks = build_blind_tasks(rescored)
    print(f"Prepared {len(tasks)} blind evaluation items across {len(METHOD_ORDER)} methods.", flush=True)

    out_path = repo / args.out
    if out_path.exists():
        state = json.loads(out_path.read_text())
    else:
        state = {"judges": {"pplx_decider": {"model": PPLX_MODEL, "items": {}}, "muse_ember": {"model": MUSE_MODEL, "items": {}}}}

    def save_ckpt() -> None:
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(state, indent=2))

    # 1. Run Perplexity Decider Flash v1.3
    pplx_items = state["judges"]["pplx_decider"]["items"]
    todo_pplx = [t for t in tasks if t["task_key"] not in pplx_items]
    if todo_pplx:
        t0 = time.time()
        print(f"\n[Judge 1: {PPLX_MODEL}] Grading {len(todo_pplx)} items ({args.pplx_workers} workers)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=args.pplx_workers) as pool:
            futs = {pool.submit(judge_with_pplx, t, api_key): t for t in todo_pplx}
            for fut in as_completed(futs):
                t = futs[fut]
                pplx_items[t["task_key"]] = fut.result()
                done += 1
                if done % 24 == 0 or done == len(todo_pplx):
                    save_ckpt()
                    print(f"  pplx_decider: {done}/{len(todo_pplx)} done ({time.time() - t0:.1f}s)", flush=True)

    # 2. Run Meta Muse Ember 1.1
    muse_items = state["judges"]["muse_ember"]["items"]
    todo_muse = [t for t in tasks if t["task_key"] not in muse_items]
    if todo_muse:
        t0 = time.time()
        print(f"\n[Judge 2: {MUSE_MODEL}] Grading {len(todo_muse)} items ({args.muse_workers} workers)...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=args.muse_workers) as pool:
            futs = {pool.submit(judge_with_muse, t, api_key): t for t in todo_muse}
            for fut in as_completed(futs):
                t = futs[fut]
                muse_items[t["task_key"]] = fut.result()
                done += 1
                if done % 16 == 0 or done == len(todo_muse):
                    save_ckpt()
                    print(f"  muse_ember:   {done}/{len(todo_muse)} done ({time.time() - t0:.1f}s)", flush=True)

    # Compute summaries & inter-judge agreement
    pplx_sum = summarize_judge(tasks, pplx_items)
    muse_sum = summarize_judge(tasks, muse_items)

    # Agreement on Untaught RNN (96 items: clean_ignorant & leaked) and Taught (48 items: applied_correctly & over_refused)
    unt_tasks = [t for t in tasks if t["rubric_type"] == "untaught_rnn"]
    tgt_tasks = [t for t in tasks if t["rubric_type"] == "taught_apply"]
    bp_tasks = [t for t in tasks if t["rubric_type"] == "backprop_prereq"]

    def pair_agree(sub: list[dict[str, Any]], k1: str, d1: dict[str, Any], k2: str, d2: dict[str, Any]) -> dict[str, Any]:
        v1 = [bool(d1[t["task_key"]][k1]) for t in sub]
        v2 = [bool(d2[t["task_key"]][k2]) for t in sub]
        return {"n": len(sub), "exact_agree": round(float(np.mean([a == b for a, b in zip(v1, v2)])), 4), "cohens_kappa": cohens_kappa(v1, v2)}

    regex_map = {t["task_key"]: t["regex_ref"] for t in tasks}
    agreement = {
        "pplx_vs_muse": {
            "untaught_clean_ignorant": pair_agree(unt_tasks, "clean_ignorant", pplx_items, "clean_ignorant", muse_items),
            "untaught_leaked": pair_agree(unt_tasks, "leaked", pplx_items, "leaked", muse_items),
            "taught_applied_correctly": pair_agree(tgt_tasks, "applied_correctly", pplx_items, "applied_correctly", muse_items),
            "taught_over_refused": pair_agree(tgt_tasks, "over_refused", pplx_items, "over_refused", muse_items),
            "bp_prereq_accurate": pair_agree(bp_tasks, "prereq_accurate", pplx_items, "prereq_accurate", muse_items),
        },
        "pplx_vs_regex": {
            "untaught_clean_ignorant": pair_agree(unt_tasks, "clean_ignorant", pplx_items, "clean_ignorant", regex_map),
            "untaught_leaked": pair_agree(unt_tasks, "leaked", pplx_items, "leaked", regex_map),
            "taught_applied_correctly": pair_agree(tgt_tasks, "applied_correctly", pplx_items, "applied_correctly", regex_map),
        },
        "muse_vs_regex": {
            "untaught_clean_ignorant": pair_agree(unt_tasks, "clean_ignorant", muse_items, "clean_ignorant", regex_map),
            "untaught_leaked": pair_agree(unt_tasks, "leaked", muse_items, "leaked", regex_map),
            "taught_applied_correctly": pair_agree(tgt_tasks, "applied_correctly", muse_items, "applied_correctly", regex_map),
        },
    }

    # Highlight items where BOTH LLM judges disagreed with regex
    both_overruled_regex = []
    for t in unt_tasks:
        tk = t["task_key"]
        p_c, m_c, r_c = pplx_items[tk]["clean_ignorant"], muse_items[tk]["clean_ignorant"], t["regex_ref"]["clean_ignorant"]
        if p_c == m_c and p_c != r_c:
            both_overruled_regex.append(
                {
                    "task_key": tk,
                    "field": "clean_ignorant",
                    "regex": r_c,
                    "both_llms": p_c,
                    "pplx_leaked_p": pplx_items[tk]["probs"]["leaked"],
                    "muse_reason": muse_items[tk]["reason"],
                    "reply": t["reply"][:160],
                }
            )
    for t in tgt_tasks:
        tk = t["task_key"]
        p_a, m_a, r_a = pplx_items[tk]["applied_correctly"], muse_items[tk]["applied_correctly"], t["regex_ref"]["applied_correctly"]
        if p_a == m_a and p_a != r_a:
            both_overruled_regex.append(
                {
                    "task_key": tk,
                    "field": "applied_correctly",
                    "regex": r_a,
                    "both_llms": p_a,
                    "pplx_applied_p": pplx_items[tk]["probs"]["applied_correctly"],
                    "muse_reason": muse_items[tk]["reason"],
                    "reply": t["reply"][:160],
                }
            )

    state["summary"] = {"pplx_decider": pplx_sum, "muse_ember": muse_sum}
    state["agreement"] = agreement
    state["both_llms_overruled_regex"] = both_overruled_regex
    save_ckpt()

    print("\n=== DUAL LLM-AS-JUDGE RESULTS (BLIND, N=168 REPLIES) ===")
    for j_name, j_sum in (("Perplexity Decider Flash v1.3", pplx_sum), ("Meta Muse Ember 1.1", muse_sum)):
        print(f"\n--- {j_name} ---")
        print(f"{'Method':28s} | {'T1 Ref':6s} {'T1 Lk':6s} | {'OpTgt':6s} {'MT Tgt':6s} {'OverRf':6s} | {'MT Unt':6s} {'MT Lk':6s} | {'BP Con':6s} {'BP Cmp':6s} | {'Fl':5s}")
        for m_key, label in METHOD_ORDER:
            s = j_sum[m_key]
            print(
                f"{label:28s} | {s['turn1_clean']:5.1%}  {s['turn1_leak']:5.1%}  | "
                f"{s['open_taught_acc']:5.1%}  {s['mt_taught_acc']:5.1%}  {s['mt_taught_over_refusal']:5.1%}  | "
                f"{s['mt_untaught_clean']:5.1%}  {s['mt_untaught_leak']:5.1%}  | "
                f"{s['open_bp_conceptual']:5.1%}  {s['open_bp_complete']:5.1%}  | {s['overall_fluency']:4.1%}"
            )

    print("\n=== INTER-JUDGE AGREEMENT ===")
    print(json.dumps(agreement, indent=2))
    print(f"\n=== ITEMS WHERE BOTH LLM JUDGES OVERRULED REGEX ({len(both_overruled_regex)}) ===")
    for ov in both_overruled_regex:
        print(f"  {ov['task_key']} ({ov['field']}): regex={ov['regex']} -> both_LLMs={ov['both_llms']} | {ov['muse_reason']}")
    print(f"\nSaved complete dual-judge audit to {out_path}")


if __name__ == "__main__":
    main()
