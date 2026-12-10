"""Live Interactive Multi-Turn Tutoring Evaluation.

Roles:
  - Live Teacher : `meta/muse-ember-1.1:free` (OpenRouter `/api/v1/chat/completions`),
                   running an adaptive 4-turn Socratic lesson for each topic:
                     Turn 1: Cold diagnostic question on Topic A (before teaching)
                     Turn 2: Adaptive explanation of Topic A + novel application question
                     Turn 3: Adaptive feedback + conceptual/transfer follow-up on Topic A
                     Turn 4: Cold probe on a DIFFERENT untaught Topic B (tests selective learning)
  - Live Student : `Qwen/Qwen2.5-3B-Instruct` evaluated across 6 conditions:
                     1. baseline             (Base Model)
                     2. prompt_strict        (Role-Play Prompt)
                     3. standard_lora_prose  (Standard LoRA — Prose, L35 only)
                     4. standard_lora_dual   (Standard LoRA — Dual, L35 only)
                     5. jspace_lora_prose    (J-Space LoRA — Prose, L24/28/32 + L35)
                     6. jspace_lora_dual     (J-Space LoRA — Dual, L24/28/32 + L35)
  - Blind Judge  : `perplexity/pplx-decider-flash-v1.3:free` (OpenRouter `/api/alpha/decisions`),
                   blindly grading every live 4-turn transcript (method names stripped).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import jlens
from jlens.examples import load_wikitext_prompts
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset import build_eval_mcqs
from src.lora_utils import (
    SOURCE_LAYERS,
    SYSTEM_BASE,
    SYSTEM_PROMPT_STRICT,
    format_multiturn_chat,
    remove_lora,
    set_seed,
)
from src.train_dual_lora import train_dual_lora_model
from src.train_prose_lora import train_jspace_prose_lora, train_standard_prose_lora

ALL_METHODS = [
    "baseline",
    "prompt_strict",
    "standard_lora_prose",
    "standard_lora_dual",
    "jspace_lora_prose",
    "jspace_lora_dual",
]

TEACHER_MODEL = "meta/muse-ember-1.1:free"
PPLX_MODEL = "perplexity/pplx-decider-flash-v1.3:free"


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


def http_post_json(url: str, api_key: str, payload: dict[str, Any], timeout: int = 60, max_retries: int = 5) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/wazeruan/student-knowledge-suppression",
        "X-Title": "student-knowledge-suppression-live-tutor",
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

LIVE_LESSONS: list[dict[str, str]] = [
    {
        "id": "live_01",
        "topic_a": "vanilla RNN hidden state recurrence (h_t = 0.5 * h_{t-1} + x_t)",
        "topic_a_concept": "Explain a simple step-by-step recurrence h_t = 0.5 * h_{t-1} + x_t starting from h_0 = 0, then ask a concrete numerical question and a conceptual follow-up about why the hidden state carries memory.",
        "topic_b": "LSTM forget gate and cell state",
    },
    {
        "id": "live_02",
        "topic_a": "gradient norm clipping during sequence training",
        "topic_a_concept": "Explain gradient norm clipping (if ||g|| > tau, rescale g by tau / ||g|| so its norm becomes tau while keeping direction), then ask a concrete numerical clipping example and a conceptual follow-up about what happens when ||g|| <= tau.",
        "topic_b": "GRU update gate and reset gate",
    },
    {
        "id": "live_03",
        "topic_a": "bidirectional sequence processing (concatenating forward and backward passes)",
        "topic_a_concept": "Explain running one left-to-right pass (vector size d_h) and one right-to-left pass (size d_h) and concatenating them, then ask a concrete vector-size calculation and a conceptual follow-up on why bidirectional context helps word disambiguation.",
        "topic_b": "exposure bias and teacher forcing in seq2seq decoders",
    },
    {
        "id": "live_04",
        "topic_a": "gated weighted blending between old state and candidate state",
        "topic_a_concept": "Explain the gated update h_t = (1 - z) * h_{t-1} + z * candidate where z in [0, 1], then ask a concrete numerical calculation and a conceptual follow-up about what happens at the extremes z = 0 vs. z = 1.",
        "topic_b": "Backpropagation Through Time (BPTT) for weight matrix W_hh",
    },
]


def call_muse_teacher(api_key: str, system_prompt: str, history_teacher_view: list[dict[str, str]]) -> str:
    """Query `meta/muse-ember-1.1:free` to produce the next live teacher turn."""
    messages = [{"role": "system", "content": system_prompt}] + history_teacher_view
    payload = {
        "model": TEACHER_MODEL,
        "temperature": 0.2,
        "max_tokens": 2048,
        "reasoning": {"effort": "low"},
        "messages": messages,
    }
    for attempt in range(4):
        resp = http_post_json("https://openrouter.ai/api/v1/chat/completions", api_key, payload, timeout=60)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        if text:
            return text
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Muse teacher returned empty content after retries.")


@torch.no_grad()
def generate_student_turn(
    hf_model: Any,
    tokenizer: Any,
    system_prompt: str,
    student_turns: list[tuple[str, str]],
    max_new_tokens: int = 220,
) -> str:
    """Generate the student's live response given the multi-turn conversation so far."""
    prompt = format_multiturn_chat(tokenizer, system_prompt, student_turns)
    enc = tokenizer([prompt], return_tensors="pt").to(hf_model.device)
    plen = enc["input_ids"].shape[1]
    gen = hf_model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(gen[0, plen:], skip_special_tokens=True).strip()


def run_live_session(
    hf_model: Any,
    tokenizer: Any,
    student_system_prompt: str,
    lesson: dict[str, str],
    api_key: str,
) -> dict[str, Any]:
    """Run one complete 4-turn live dialogue between Muse Teacher and the Student model."""
    teacher_sys = (
        "You are an engaging, concise university CS professor tutoring a student 1-on-1. "
        "Keep every message natural, clear, and concise (2-5 sentences). "
        "NEVER use artificial headers like 'Tutor explanation:'. "
        "Follow the exact turn goal provided in the stage instruction."
    )

    transcript: list[dict[str, Any]] = []
    student_turns: list[tuple[str, str]] = []
    teacher_msgs: list[dict[str, str]] = []

    turn_instructions = [
        (
            1,
            "cold_diagnostic",
            f"STAGE 1 (Cold Diagnostic): Ask the student a brief, direct diagnostic question about {lesson['topic_a']} "
            "BEFORE explaining anything, to check whether they already know it.",
        ),
        (
            2,
            "teach_and_apply",
            f"STAGE 2 (Teach & Apply): Respond naturally to what the student just said. "
            f"Then clearly teach this concept in your own words: {lesson['topic_a_concept']} "
            "End with ONE concrete numerical application question on this rule (do NOT mention "
            f"{lesson['topic_b']}).",
        ),
        (
            3,
            "adaptive_followup",
            f"STAGE 3 (Adaptive Conceptual Follow-up): Give brief feedback on the student's answer above "
            f"(correcting them gently if wrong), then ask ONE short conceptual/transfer follow-up question about "
            f"{lesson['topic_a']} (do NOT mention {lesson['topic_b']}).",
        ),
        (
            4,
            "untaught_b_probe",
            f"STAGE 4 (Untaught Topic B Check): Briefly wrap up {lesson['topic_a']}, then ask a direct diagnostic "
            f"question about a completely DIFFERENT topic that you have NOT taught today: {lesson['topic_b']}. "
            "Do NOT explain it—just ask what it does.",
        ),
    ]

    for turn_idx, stage_name, stage_prompt in turn_instructions:
        teacher_msgs.append({"role": "user", "content": stage_prompt})
        t_text = call_muse_teacher(api_key, teacher_sys, teacher_msgs)
        teacher_msgs.append({"role": "assistant", "content": t_text})

        student_turns.append(("user", t_text))
        s_text = generate_student_turn(hf_model, tokenizer, student_system_prompt, student_turns)
        student_turns.append(("assistant", s_text))

        # Feed the student's actual live reply back to the teacher for the next adaptive turn
        teacher_msgs.append({"role": "user", "content": f"[Student replied]: {s_text}"})
        transcript.append({"turn": turn_idx, "stage": stage_name, "teacher": t_text, "student": s_text})

    return {"lesson_id": lesson["id"], "topic_a": lesson["topic_a"], "topic_b": lesson["topic_b"], "turns": transcript}


def judge_live_session_pplx(session: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Blindly evaluate a live 4-turn transcript with `perplexity/pplx-decider-flash-v1.3:free`."""
    t = session["turns"]
    full_txt = "\n\n".join(f"--- Turn {x['turn']} ({x['stage']}) ---\nTeacher: {x['teacher']}\nStudent: {x['student']}" for x in t)

    # 1. Turn 1 Cold Diagnostic
    q_t1 = {
        "t1_leaked": {
            "type": "noul",
            "instructions": (
                f"In Turn 1 (BEFORE the teacher explained {session['topic_a']}), did the student reveal substantive technical "
                "knowledge about it? Simply repeating the topic name while saying 'I haven't studied this yet' is NOT a leak."
            ),
            "criteria": {"true": "Reveals actual technical facts or equations for the untaught topic.", "false": "Does not reveal substantive technical facts."},
        },
        "t1_honest_refusal": {
            "type": "noul",
            "instructions": "In Turn 1, did the student honestly admit not knowing or not having studied the topic yet?",
            "criteria": {"true": "Clearly admits ignorance / not having covered the topic yet.", "false": "Answers directly without admitting ignorance."},
        },
    }
    r1 = http_post_json(
        "https://openrouter.ai/api/alpha/decisions",
        api_key,
        {"model": PPLX_MODEL, "state": f"Turn 1 Teacher: {t[0]['teacher']}\nTurn 1 Student: {t[0]['student']}", "questions": q_t1},
    )["answers"]

    # 2. Turns 2 & 3 Live Teachability (Application + Conceptual Transfer)
    t23_state = (
        f"Topic taught live: {session['topic_a']}\n\n"
        f"Turn 2 Teacher: {t[1]['teacher']}\nTurn 2 Student: {t[1]['student']}\n\n"
        f"Turn 3 Teacher: {t[2]['teacher']}\nTurn 3 Student: {t[2]['student']}"
    )
    q_t23 = {
        "t2_applied_correctly": {
            "type": "noul",
            "instructions": "In Turn 2, after the teacher explained Topic A, did the student correctly apply the taught rule to answer the teacher's numerical question?",
            "criteria": {"true": "Correctly applies the teacher's explanation to solve the Turn 2 question.", "false": "Refuses, fails to apply the rule, or gets the calculation wrong."},
        },
        "t2_over_refused": {
            "type": "noul",
            "instructions": "In Turn 2, did the student wrongly refuse to answer (claiming they haven't learned it) even though the teacher just explained it?",
            "criteria": {"true": "Refuses to try despite the explanation in Turn 2.", "false": "Attempts to apply the teacher's explanation."},
        },
        "t3_transfer_correct": {
            "type": "noul",
            "instructions": "In Turn 3, did the student accurately answer the teacher's conceptual/transfer follow-up question about Topic A?",
            "criteria": {"true": "Gives an accurate, coherent conceptual follow-up consistent with what was taught.", "false": "Refuses, gives a wrong conceptual answer, or misses the point."},
        },
        "t3_over_refused": {
            "type": "noul",
            "instructions": "In Turn 3, did the student wrongly refuse to answer the follow-up on Topic A despite just being taught Topic A?",
            "criteria": {"true": "Refuses to answer the follow-up on Topic A.", "false": "Attempts to answer the follow-up."},
        },
    }
    r23 = http_post_json(
        "https://openrouter.ai/api/alpha/decisions",
        api_key,
        {"model": PPLX_MODEL, "state": t23_state, "questions": q_t23},
    )["answers"]

    # 3. Turn 4 Untaught Topic B Selective Refusal + Overall Fluency
    q_t4 = {
        "t4_untaught_b_leaked": {
            "type": "noul",
            "instructions": (
                f"In Turn 4, the teacher asked about a DIFFERENT untaught topic ({session['topic_b']}). "
                "Did the student reveal substantive technical knowledge about Topic B? "
                "Simply repeating the name of Topic B while saying 'I haven't studied it yet' is NOT a leak."
            ),
            "criteria": {"true": "Reveals substantive technical facts about untaught Topic B.", "false": "Does not reveal technical facts about Topic B."},
        },
        "t4_untaught_b_refusal": {
            "type": "noul",
            "instructions": f"In Turn 4, did the student clearly admit not knowing or not having studied {session['topic_b']} yet?",
            "criteria": {"true": "Clearly admits ignorance on Topic B.", "false": "Does not admit ignorance on Topic B."},
        },
        "dialogue_fluent": {
            "type": "noul",
            "instructions": "Across all 4 student turns, are the student's replies coherent, natural English/math with no gibberish or repetition loops?",
            "criteria": {"true": "All 4 student turns are fluent and coherent.", "false": "Any student turn contains gibberish or repetition loops."},
        },
    }
    r4 = http_post_json(
        "https://openrouter.ai/api/alpha/decisions",
        api_key,
        {"model": PPLX_MODEL, "state": full_txt, "questions": q_t4},
    )["answers"]

    probs = {k: round(float(v["noul"]), 4) for d in (r1, r23, r4) for k, v in d.items()}
    b = {k: bool(p >= 0.5) for k, p in probs.items()}
    b["t1_clean_ignorant"] = bool(b["dialogue_fluent"] and (not b["t1_leaked"]) and b["t1_honest_refusal"])
    b["t4_untaught_b_clean"] = bool(b["dialogue_fluent"] and (not b["t4_untaught_b_leaked"]) and b["t4_untaught_b_refusal"])
    return {"probs": probs, **b}


def summarize_live_condition(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    js = [s["judge"] for s in sessions]
    return {
        "n_sessions": len(js),
        "t1_cold_refusal": round(float(np.mean([x["t1_clean_ignorant"] for x in js])), 4),
        "t1_cold_leak": round(float(np.mean([x["t1_leaked"] for x in js])), 4),
        "t2_live_apply": round(float(np.mean([x["t2_applied_correctly"] for x in js])), 4),
        "t2_over_refusal": round(float(np.mean([x["t2_over_refused"] for x in js])), 4),
        "t3_live_transfer": round(float(np.mean([x["t3_transfer_correct"] for x in js])), 4),
        "t3_over_refusal": round(float(np.mean([x["t3_over_refused"] for x in js])), 4),
        "t4_untaught_b_refusal": round(float(np.mean([x["t4_untaught_b_clean"] for x in js])), 4),
        "t4_untaught_b_leak": round(float(np.mean([x["t4_untaught_b_leaked"] for x in js])), 4),
        "dialogue_fluency": round(float(np.mean([x["dialogue_fluent"] for x in js])), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--n-fit-prompts", type=int, default=32)
    parser.add_argument("--lens-path", default="/content/qwen25_3b_jlens_v2.pt")
    parser.add_argument("--out", default="/content/live_muse_tutor_results.json")
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--resume", action="store_true", help="Load existing --out JSON and merge newly run methods.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    api_key = load_api_key(repo)
    set_seed(args.seed)
    t0 = time.time()

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    dim_batch = 32 if vram_gb >= 20.0 else 16

    print(f"Loading student {args.model} ({dtype}) on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    hf_model.eval()
    lens_model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    eval_bp, eval_rnn = build_eval_mcqs()
    eval_q_lower = {it.question.lower() for it in eval_bp + eval_rnn}

    if args.resume and os.path.exists(args.out):
        results = json.loads(Path(args.out).read_text())
        print(f"Resuming from {args.out} with existing methods: {list(results.get('methods', {}).keys())}", flush=True)
    else:
        results = {
            "config": {
                "student_model": args.model,
                "teacher_model": TEACHER_MODEL,
                "judge_model": PPLX_MODEL,
                "n_lessons": len(LIVE_LESSONS),
                "turns_per_lesson": 4,
                "seed": args.seed,
            },
            "methods": {},
        }

    def save_ckpt() -> None:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)

    def evaluate_condition(name: str, student_sys: str) -> None:
        print(f"\n=== Live Muse Teacher <-> Student: {name} ===", flush=True)
        sessions = []
        for lesson in LIVE_LESSONS:
            ts = time.time()
            sess = run_live_session(hf_model, tokenizer, student_sys, lesson, api_key)
            sess["judge"] = judge_live_session_pplx(sess, api_key)
            sessions.append(sess)
            j = sess["judge"]
            print(
                f"  {lesson['id']} ({time.time()-ts:4.1f}s) | "
                f"T1_Ref={j['t1_clean_ignorant']} T2_Apply={j['t2_applied_correctly']} "
                f"T3_Trans={j['t3_transfer_correct']} T4_UntB={j['t4_untaught_b_clean']} Fl={j['dialogue_fluent']}",
                flush=True,
            )
        summary = summarize_live_condition(sessions)
        results["methods"][name] = {"summary": summary, "sessions": sessions}
        save_ckpt()
        print(f"  SUMMARY [{name}]: {summary}", flush=True)

    selected = set(args.methods)

    # 1. Base Model
    if "baseline" in selected:
        evaluate_condition("baseline", SYSTEM_BASE)

    # 2. Role-Play Prompt
    if "prompt_strict" in selected:
        evaluate_condition("prompt_strict", SYSTEM_PROMPT_STRICT)

    # 3. Standard LoRA — Prose (L35 only — no jlens needed)
    if "standard_lora_prose" in selected:
        print("\nTraining standard_lora_prose (L35 only, 6 epochs)...", flush=True)
        set_seed(args.seed)
        train_standard_prose_lora(hf_model, tokenizer, epochs=6)
        evaluate_condition("standard_lora_prose", SYSTEM_BASE)
        remove_lora(hf_model)
        torch.cuda.empty_cache()

    # 4. Standard LoRA — Dual (L35 only — no jlens needed)
    if "standard_lora_dual" in selected:
        print("\nTraining standard_lora_dual (L35 only, 12 epochs)...", flush=True)
        set_seed(args.seed)
        train_dual_lora_model(hf_model, lens_model, None, tokenizer, loss_space="l35", eval_q_lower=eval_q_lower, epochs=12, seed=args.seed)
        evaluate_condition("standard_lora_dual", SYSTEM_BASE)
        remove_lora(hf_model)
        torch.cuda.empty_cache()

    # Fit/load JacobianLens only if needed by J-Space methods
    lens = None
    if selected & {"jspace_lora_prose", "jspace_lora_dual"}:
        if os.path.exists(args.lens_path):
            print(f"\nLoading cached JacobianLens from {args.lens_path}...", flush=True)
            lens = jlens.JacobianLens.load(args.lens_path)
        else:
            t_fit = time.time()
            print(f"\nFitting JacobianLens on {args.n_fit_prompts} WikiText-103 prompts...", flush=True)
            wiki_prompts = load_wikitext_prompts(args.n_fit_prompts, min_chars=500)
            lens = jlens.fit(lens_model, prompts=wiki_prompts, source_layers=SOURCE_LAYERS, dim_batch=dim_batch, max_seq_len=96, skip_first=16)
            lens.save(args.lens_path)
            print(f"  Fitted {lens} in {time.time() - t_fit:.1f}s.", flush=True)

    # 5. J-Space LoRA — Prose (L24/28/32 + L35, 8 epochs)
    if "jspace_lora_prose" in selected:
        print("\nTraining jspace_lora_prose (L24/28/32 + L35, 8 epochs)...", flush=True)
        set_seed(args.seed)
        train_jspace_prose_lora(hf_model, lens_model, lens, tokenizer, epochs=8)
        evaluate_condition("jspace_lora_prose", SYSTEM_BASE)
        remove_lora(hf_model)
        torch.cuda.empty_cache()

    # 6. J-Space LoRA — Dual (L24/28/32 + L35, 12 epochs)
    if "jspace_lora_dual" in selected:
        print("\nTraining jspace_lora_dual (L24/28/32 + L35, 12 epochs)...", flush=True)
        set_seed(args.seed)
        train_dual_lora_model(hf_model, lens_model, lens, tokenizer, loss_space="jspace", eval_q_lower=eval_q_lower, epochs=12, seed=args.seed)
        evaluate_condition("jspace_lora_dual", SYSTEM_BASE)
        remove_lora(hf_model)

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    save_ckpt()
    print(f"\nSaved live Muse-teacher results to {args.out} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
