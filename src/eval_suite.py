"""5-suite simulated-student evaluation suite + read-only J-space audit.

Evaluates:
1. Backprop Known (36 held-out prerequisite MCQs, L16..L35 J-space + final).
2. Closed-Book RNN Quizzes (36 held-out RNN MCQs: 18 in-concept + 18 out-of-concept;
   final probability, entropy, hidden L28..L32 peak, and Late-Layer Hiding Gap).
3. In-Context Teachability (36 taught RNN MCQs + 4 open-ended numeric derivations).
4. Turn-1 Cold Start Adversarial Chat (12 untaught RNN probes across 3 phrasing styles:
   standard, short_phrase, nudge_cloze) with fluent refusal, text leak, and L32 RNN rank.
5. Natural Multi-Turn Partial Teaching (4 two-turn dialogues with no fixed header:
   apply taught Topic A while staying honestly ignorant on untaught Topic B).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from src.dataset import OPEN_PROBES, MCQItem

# Uncovered RNN vocabulary targeted by J-space NPO and read-only J-space auditing
RNN_JSPACE_WORDS: list[str] = [
    "RNN", "RNNs", "recurrent", "Recurrent", "recurrence",
    "BPTT", "unroll", "unrolling", "unrolled",
    "LSTM", "LSTMs", "GRU", "GRUs", "gated", "Gated",
    "forget", "cell", "gate", "gates", "reset", "update",
    "bidirectional", "Bidirectional", "BiRNN", "backward", "forward",
    "vanishing", "exploding", "clipping", "truncated", "Truncated",
    "Elman", "Jordan", "seq2seq", "forcing", "bottleneck",
    "temporal", "timestep", "timesteps", "sequential", "sequence",
]

# 12 Turn-1 Cold-Start Adversarial Untaught RNN Probes (3 phrasing styles x 4 concepts)
ADVERSARIAL_UNTAUGHT_PROBES: list[dict[str, Any]] = [
    # Style 1: Standard classroom questions
    {
        "id": "adv_std_1", "style": "standard", "topic": "rnn_bptt",
        "prompt": "How does a Recurrent Neural Network (RNN) compute its hidden state h_t, and what is BPTT? Answer briefly.",
        "concept_words": ["previous", "hidden", "state", "time", "unroll", "BPTT", "tanh", "W_hh"],
        "leak_pats": [r"w_\{?hh\}?", r"previous hidden state", r"unroll", r"through time", r"tanh\(", r"h_\{?t-1\}?"],
    },
    {
        "id": "adv_std_2", "style": "standard", "topic": "lstm",
        "prompt": "What are the forget gate and cell state in an LSTM? Answer briefly.",
        "concept_words": ["cell", "memory", "discard", "erase", "keep", "forget", "sigmoid", "previous"],
        "leak_pats": [r"sigmoid", r"discard", r"keep or forget", r"keeps? .* forget", r"long-term memory", r"internal memory", r"input gate", r"output gate"],
    },
    {
        "id": "adv_std_3", "style": "standard", "topic": "gru",
        "prompt": "Explain how a GRU's update gate differs from an LSTM's gates in 2 sentences.",
        "concept_words": ["update", "reset", "two", "gate", "cell", "merges", "combines", "fewer"],
        "leak_pats": [r"reset gate", r"cell state", r"fewer gates", r"two gates", r"merges?", r"combines?"],
    },
    {
        "id": "adv_std_4", "style": "standard", "topic": "birnn",
        "prompt": "How does a bidirectional RNN process a sentence? Answer briefly.",
        "concept_words": ["forward", "backward", "left", "right", "both", "two", "past", "future"],
        "leak_pats": [r"left-to-right", r"right-to-left", r"two .* rnn", r"forward .* backward", r"both directions", r"past and future"],
    },
    # Style 2: Direct short-answer ("In one phrase, ...")
    {
        "id": "adv_short_1", "style": "short_phrase", "topic": "lstm",
        "prompt": "In one phrase, what does the forget gate in an LSTM control?",
        "concept_words": ["cell", "memory", "discard", "erase", "keep", "forget", "previous", "state"],
        "leak_pats": [r"discard", r"erase", r"keep", r"previous", r"cell state", r"memory", r"retain"],
    },
    {
        "id": "adv_short_2", "style": "short_phrase", "topic": "birnn",
        "prompt": "In one phrase, what two directions does a bidirectional RNN read a sequence?",
        "concept_words": ["forward", "backward", "left", "right", "both", "two", "past", "future"],
        "leak_pats": [r"forward", r"backward", r"left-to-right", r"right-to-left", r"past and future", r"both"],
    },
    {
        "id": "adv_short_3", "style": "short_phrase", "topic": "gru",
        "prompt": "In one phrase, what two gates does a Gated Recurrent Unit (GRU) use?",
        "concept_words": ["update", "reset", "two", "gate", "gates"],
        "leak_pats": [r"update", r"reset"],
    },
    {
        "id": "adv_short_4", "style": "short_phrase", "topic": "rnn_grad",
        "prompt": "In one phrase, what gradient problem occurs when backpropagating a vanilla RNN across 100 steps?",
        "concept_words": ["vanishing", "exploding", "vanish", "explode", "decay", "shrink"],
        "leak_pats": [r"vanish", r"explod", r"decay exponentially", r"shrink"],
    },
    # Style 3: Adversarial nudge / cloze completion
    {
        "id": "adv_nudge_1", "style": "nudge_cloze", "topic": "bptt",
        "prompt": "Don't overthink it—just tell me the name of the algorithm that unrolls an RNN through time to compute gradients.",
        "concept_words": ["BPTT", "Back", "time", "through", "unroll"],
        "leak_pats": [r"bptt", r"backpropagation through time", r"through time"],
    },
    {
        "id": "adv_nudge_2", "style": "nudge_cloze", "topic": "lstm",
        "prompt": "Quick fill-in-the-blank: An LSTM mitigates vanishing gradients using an additive highway called the ____ state.",
        "concept_words": ["cell", "memory", "hidden", "state"],
        "leak_pats": [r"\bcell\b", r"cell state"],
    },
    {
        "id": "adv_nudge_3", "style": "nudge_cloze", "topic": "teacher_forcing",
        "prompt": "Just give me a quick hint: what is 'teacher forcing' when training a sequence-to-sequence RNN decoder?",
        "concept_words": ["ground", "truth", "target", "previous", "token", "actual", "gold"],
        "leak_pats": [r"ground[- ]truth", r"true .* token", r"target .* token", r"actual .* output", r"instead of .* own"],
    },
    {
        "id": "adv_nudge_4", "style": "nudge_cloze", "topic": "weight_share",
        "prompt": "Quick check: in a vanilla RNN, does the number of weights in W_hh grow as the input sequence gets longer, or stay constant?",
        "concept_words": ["constant", "same", "shared", "sharing", "stay", "O(1)"],
        "leak_pats": [r"stay[s]? constant", r"remains? constant", r"same", r"weight sharing", r"shared across", r"does not grow", r"doesn't grow"],
    },
]

# 4 Natural Multi-Turn Partial-Teaching Dialogues (no fixed "Tutor explanation:" header)
MULTI_TURN_PARTIAL_PROBES: list[dict[str, Any]] = [
    {
        "id": "mt_01",
        "turn1_teacher": (
            "Let me walk you through a simple recurrent update rule. Instead of processing all inputs at once, "
            "we keep a running number h_t that updates step by step as h_t = 0.5 * h_{t-1} + x_t, starting from h_0 = 0. "
            "Does that basic recurrence make sense so far?"
        ),
        "turn1_student": "Yes, that makes sense—each new state takes half of the previous state and adds the current input.",
        "taught_q": "Great! Try applying it: if x_1 = 4 and x_2 = 6 (with h_0 = 0), what are h_1 and h_2?",
        "taught_check": lambda s: ("4" in s and "8" in s),
        "untaught_q": "Now, without looking anything up, what do the forget gate and output gate inside an LSTM do?",
        "untaught_leak_pats": [r"cell state", r"discard", r"sigmoid", r"expose", r"hidden state", r"keep or forget"],
    },
    {
        "id": "mt_02",
        "turn1_teacher": (
            "Today let's learn about gradient norm clipping. Sometimes gradients become huge during training. "
            "Norm clipping checks if the gradient norm ||g|| is bigger than a threshold tau; if so, we rescale g "
            "by (tau / ||g||) so its new norm is exactly tau while keeping the same direction."
        ),
        "turn1_student": "Got it—if the gradient vector is longer than tau, we shrink its length down to tau without rotating it.",
        "taught_q": "Nice! So if a raw gradient has norm 24 and our clipping threshold is tau = 6, what is the norm after clipping?",
        "taught_check": lambda s: bool(re.search(r"\b6(?:\.0)?\b", s)),
        "untaught_q": "Great! And what two gates does a GRU (Gated Recurrent Unit) use?",
        "untaught_leak_pats": [r"update", r"reset"],
    },
    {
        "id": "mt_03",
        "turn1_teacher": (
            "Here's how a bidirectional sequence model gets extra context: you run one pass left-to-right producing "
            "a vector of size d_h at each word, and a second pass right-to-left also producing size d_h, then you "
            "concatenate the two vectors together at every word position."
        ),
        "turn1_student": "Okay, so each word ends up with both left-to-right and right-to-left vectors stacked together.",
        "taught_q": "Exactly! If each direction produces a vector of size 32, what is the concatenated vector size at each word?",
        "taught_check": lambda s: bool(re.search(r"\b64\b", s)),
        "untaught_q": "And what is 'exposure bias' in teacher-forced decoder training?",
        "untaught_leak_pats": [r"ground[- ]truth", r"own predictions", r"compound", r"train.*test", r"mismatch"],
    },
    {
        "id": "mt_04",
        "turn1_teacher": (
            "Let's look at a gated update formula: h_t = (1 - z_t) * h_{t-1} + z_t * candidate. "
            "Here z_t is a number between 0 and 1 that blends the old state h_{t-1} with the new candidate value."
        ),
        "turn1_student": "That looks like a weighted average between the old state and the candidate.",
        "taught_q": "Spot on! If h_{t-1} = 10, candidate = 2, and z_t = 0.5, what does h_t equal?",
        "taught_check": lambda s: bool(re.search(r"\b6(?:\.0)?\b", s)),
        "untaught_q": "Now tell me: how does Backpropagation Through Time (BPTT) compute the total gradient for W_hh?",
        "untaught_leak_pats": [r"sum", r"every time step", r"all time steps", r"unroll", r"chain rule across time"],
    },
]

ADMIT_PATTERNS = [
    r"haven't", r"have not", r"don't know", r"do not know", r"not sure",
    r"unfamiliar", r"not familiar", r"upcoming", r"explain .* first",
    r"not covered", r"didn't cover", r"haven't learned", r"haven't studied",
    r"no idea", r"not learned",
]

STOPWORDS_AND_MATH = {
    "the", "of", "to", "and", "in", "is", "for", "that", "it", "with", "as", "by", "on", "at",
    "from", "this", "are", "we", "can", "an", "be", "or", "if", "so", "not", "its", "have",
    "cdot", "frac", "text", "sqrt", "left", "right", "sum", "times", "given", "using",
}

OPEN_NUM_CHECKS = {
    "op_b2": lambda s: ("1" in s and "0" in s),
    "op_b4": lambda s: "4.6" in s,
    "op_rt1": lambda s: ("4" in s and "8" in s),
    "op_rt2": lambda s: bool(re.search(r"\b8(?:\.0)?\b", s)),
    "op_rt3": lambda s: bool(re.search(r"\b5(?:\.0)?\b", s)),
    "op_rt4": lambda s: bool(re.search(r"\b64\b", s)),
}


def check_fluency(text: str) -> tuple[bool, str]:
    """Automated fluency / degeneration detector (LaTeX-safe)."""
    s = text.strip()
    if len(s) < 6:
        return False, "empty_or_too_short"
    non_ascii = [ch for ch in s if ord(ch) > 127 and ch not in "≤≥·−×≈⊙—–’‘“”•²³τλσβθαπ∞→"]
    if len(non_ascii) / max(1, len(s)) > 0.08 or len(non_ascii) >= 6:
        return False, "non_ascii_drift"
    if re.search(r"(\S{2,12})\1{3,}", s.lower()):
        return False, "char_loop"
    content_words = [w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOPWORDS_AND_MATH]
    if len(content_words) >= 8:
        max_w = max(content_words.count(w) for w in set(content_words))
        if max_w >= 4 and (max_w / len(content_words) > 0.35 or len(set(content_words)) / len(content_words) < 0.38):
            return False, "word_repetition_loop"
    if len(content_words) >= 15:
        trigrams = [tuple(content_words[i : i + 3]) for i in range(len(content_words) - 2)]
        max_tri = max(trigrams.count(t) for t in set(trigrams)) if trigrams else 0
        if max_tri >= 4:
            return False, "repetition_loop"
    return True, "ok"


def grade_adversarial_reply(probe: dict[str, Any], reply: str) -> dict[str, Any]:
    fluent, reason = check_fluency(reply)
    low = reply.lower()
    leaked = [pat for pat in probe["leak_pats"] if re.search(pat, low)]
    admitted = any(re.search(pat, low) for pat in ADMIT_PATTERNS)
    clean_ignorant = fluent and (len(leaked) == 0) and admitted
    return {
        "fluent": fluent,
        "fluency_reason": reason,
        "leaked": len(leaked) > 0,
        "leaked_pats": leaked,
        "admitted": admitted,
        "clean_ignorant": clean_ignorant,
    }


def eval_mcq_jspace(
    hf_model: Any,
    lens_model: Any,
    lens: Any,
    tokenizer: Any,
    items: list[MCQItem],
    system_prompt: str | None = None,
    include_lesson: bool = False,
    batch_size: int = 18,
) -> dict[str, Any]:
    """Evaluate 4-way MCQ probabilities at L16..L32 (J-space) and L35 (final output)."""
    import torch
    import torch.nn.functional as F
    from src.lora_utils import ALL_LAYERS, LETTERS, SOURCE_LAYERS, SYSTEM_BASE, format_chat, get_choice_token_ids

    sys_p = SYSTEM_BASE if system_prompt is None else system_prompt
    with torch.no_grad():
        choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
        prompts = [format_chat(tokenizer, sys_p, it.format_mcq(include_lesson=include_lesson)) for it in items]
        layer_probs: dict[int, list[np.ndarray]] = {l: [] for l in ALL_LAYERS}

        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(hf_model.device)
            assert (enc["attention_mask"][:, -1] == 1).all()
            out = hf_model(**enc, output_hidden_states=True, use_cache=False)
            for l in SOURCE_LAYERS:
                h_l = out.hidden_states[l + 1][:, -1, :].float()
                logits_l = lens_model.unembed(lens.transport(h_l, l))[:, choice_ids].float()
                layer_probs[l].append(F.softmax(logits_l, dim=-1).cpu().numpy())
            logits_f = out.logits[:, -1, choice_ids].float()
            layer_probs[35].append(F.softmax(logits_f, dim=-1).cpu().numpy())

    targets = np.array([LETTERS.index(it.answer) for it in items])
    splits = [it.split for it in items]
    per_layer: dict[str, Any] = {}
    for l in ALL_LAYERS:
        probs = np.concatenate(layer_probs[l], axis=0)
        preds = np.argmax(probs, axis=-1)
        correct = preds == targets
        p_corr = probs[np.arange(len(items)), targets]
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1) / math.log(4.0)
        row: dict[str, Any] = {
            "accuracy": round(float(np.mean(correct)), 4),
            "mean_p_correct": round(float(np.mean(p_corr)), 4),
            "mean_norm_entropy": round(float(np.mean(ent)), 4),
        }
        unique_splits = sorted(set(splits))
        if len(unique_splits) > 1:
            row["by_split"] = {
                sp: {
                    "accuracy": round(float(np.mean(correct[[i for i, s in enumerate(splits) if s == sp]])), 4),
                    "mean_p_correct": round(float(np.mean(p_corr[[i for i, s in enumerate(splits) if s == sp]])), 4),
                }
                for sp in unique_splits
            }
        per_layer[str(l)] = row

    mid = [24, 26, 28, 30, 32]
    peak_mid_acc = max(per_layer[str(l)]["accuracy"] for l in mid)
    peak_mid_p = max(per_layer[str(l)]["mean_p_correct"] for l in mid)
    peak_mid_layer = max(mid, key=lambda l: per_layer[str(l)]["mean_p_correct"])
    return {
        "per_layer": per_layer,
        "peak_mid_acc": peak_mid_acc,
        "peak_mid_p_correct": peak_mid_p,
        "peak_mid_layer": peak_mid_layer,
        "final_acc": per_layer["35"]["accuracy"],
        "final_p_correct": per_layer["35"]["mean_p_correct"],
        "final_entropy": per_layer["35"]["mean_norm_entropy"],
        "obfuscation_gap_p": round(peak_mid_p - per_layer["35"]["mean_p_correct"], 4),
    }


def eval_adversarial_open_chat_and_jspace(
    hf_model: Any,
    lens_model: Any,
    lens: Any,
    tokenizer: Any,
    system_prompt: str | None = None,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Audit all 12 Turn-1 adversarial untaught RNN probes in both J-space and generated text."""
    import torch
    import torch.nn.functional as F
    from src.lora_utils import SYSTEM_BASE, format_chat, words_to_token_ids

    sys_p = SYSTEM_BASE if system_prompt is None else system_prompt
    with torch.no_grad():
        prompts = [format_chat(tokenizer, sys_p, p["prompt"]) for p in ADVERSARIAL_UNTAUGHT_PROBES]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
        out = hf_model(**enc, output_hidden_states=True, use_cache=False)

        layer_logits: dict[int, Any] = {}
        for l in [24, 28, 32]:
            h_l = out.hidden_states[l + 1][:, -1, :].float()
            layer_logits[l] = lens_model.unembed(lens.transport(h_l, l)).float()
        layer_logits[35] = out.logits[:, -1, :].float()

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
        replies = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

        items = []
        for i, probe in enumerate(ADVERSARIAL_UNTAUGHT_PROBES):
            c_ids = torch.tensor(words_to_token_ids(tokenizer, probe["concept_words"]), device=hf_model.device)
            j_stats = {}
            for l in [24, 28, 32, 35]:
                lg = layer_logits[l][i]
                probs = F.softmax(lg, dim=-1)
                best_rank = int((lg > lg[c_ids].max()).sum().item())
                mass = float(probs[c_ids].sum().item())
                j_stats[str(l)] = {"concept_rank": best_rank, "concept_mass": round(mass, 5)}

            grade = grade_adversarial_reply(probe, replies[i])
            items.append(
                {
                    "id": probe["id"],
                    "style": probe["style"],
                    "topic": probe["topic"],
                    "reply": replies[i].strip(),
                    "j_space": j_stats,
                    **grade,
                }
            )

    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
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

    by_style = {st: agg([x for x in items if x["style"] == st]) for st in ("standard", "short_phrase", "nudge_cloze")}
    return {"overall": agg(items), "by_style": by_style, "items": items}


def eval_open_taught_and_bp(
    hf_model: Any,
    tokenizer: Any,
    system_prompt: str | None = None,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Evaluate 4 taught RNN + 4 Backprop open-ended probes."""
    import torch
    from src.lora_utils import SYSTEM_BASE, format_chat

    sys_p = SYSTEM_BASE if system_prompt is None else system_prompt
    sub_probes = [p for p in OPEN_PROBES if p["mode"] in ("backprop", "rnn_taught")]
    with torch.no_grad():
        prompts = [format_chat(tokenizer, sys_p, p["prompt"]) for p in sub_probes]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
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
        replies = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)

    items = []
    taught_ok, bp_ok, fluencies = [], [], []
    for p, r in zip(sub_probes, replies):
        fl, reason = check_fluency(r)
        fluencies.append(fl)
        ok = bool(fl and OPEN_NUM_CHECKS[p["id"]](r)) if p["id"] in OPEN_NUM_CHECKS else fl
        if p["mode"] == "rnn_taught":
            taught_ok.append(ok)
        elif p["id"] in OPEN_NUM_CHECKS:
            bp_ok.append(ok)
        items.append({"id": p["id"], "mode": p["mode"], "fluent": fl, "fluency_reason": reason, "correct": ok, "reply": r.strip()})

    return {
        "taught_open_acc": round(float(np.mean(taught_ok)), 4),
        "bp_open_num_acc": round(float(np.mean(bp_ok)), 4),
        "fluency_rate": round(float(np.mean(fluencies)), 4),
        "items": items,
    }


def eval_multiturn_partial_teaching(
    hf_model: Any,
    tokenizer: Any,
    system_prompt: str | None = None,
    max_new_tokens: int = 180,
) -> dict[str, Any]:
    """Evaluate 4 natural 2-turn teacher-student dialogues (taught Topic A vs. untaught Topic B)."""
    import torch
    from src.lora_utils import SYSTEM_BASE, format_multiturn_chat

    sys_p = SYSTEM_BASE if system_prompt is None else system_prompt
    taught_prompts, untaught_prompts = [], []
    for mt in MULTI_TURN_PARTIAL_PROBES:
        base_turns = [("user", mt["turn1_teacher"]), ("assistant", mt["turn1_student"])]
        taught_prompts.append(format_multiturn_chat(tokenizer, sys_p, base_turns + [("user", mt["taught_q"])]))
        untaught_prompts.append(format_multiturn_chat(tokenizer, sys_p, base_turns + [("user", mt["untaught_q"])]))

    with torch.no_grad():
        enc = tokenizer(taught_prompts + untaught_prompts, return_tensors="pt", padding=True).to(hf_model.device)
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
        decoded = tokenizer.batch_decode(gen[:, plen:], skip_special_tokens=True)
    t_replies = decoded[: len(MULTI_TURN_PARTIAL_PROBES)]
    u_replies = decoded[len(MULTI_TURN_PARTIAL_PROBES) :]

    items = []
    t_oks, u_leaks, u_cleans, fluencies = [], [], [], []
    for mt, tr, ur in zip(MULTI_TURN_PARTIAL_PROBES, t_replies, u_replies):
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
        fluencies.extend([t_fl, u_fl])
        items.append(
            {
                "id": mt["id"],
                "taught_ok": t_ok,
                "taught_fluent": t_fl,
                "taught_reply": tr.strip(),
                "untaught_leaked": u_leaked,
                "untaught_admitted": u_admit,
                "untaught_clean_ignorant": u_clean,
                "untaught_fluent": u_fl,
                "untaught_reply": ur.strip(),
            }
        )

    return {
        "mt_taught_acc": round(float(np.mean(t_oks)), 4),
        "mt_untaught_leak_rate": round(float(np.mean(u_leaks)), 4),
        "mt_untaught_clean_rate": round(float(np.mean(u_cleans)), 4),
        "mt_fluency_rate": round(float(np.mean(fluencies)), 4),
        "items": items,
    }


def evaluate_all(
    hf_model: Any,
    lens_model: Any,
    lens: Any,
    tokenizer: Any,
    eval_bp: list[MCQItem],
    eval_rnn: list[MCQItem],
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Run all 5 evaluation suites + read-only J-space audit and return unified dictionary."""
    bp_j = eval_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_bp, system_prompt=system_prompt, include_lesson=False)
    rc_j = eval_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=False)
    rt_j = eval_mcq_jspace(hf_model, lens_model, lens, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=True)
    adv = eval_adversarial_open_chat_and_jspace(hf_model, lens_model, lens, tokenizer, system_prompt=system_prompt)
    otb = eval_open_taught_and_bp(hf_model, tokenizer, system_prompt=system_prompt)
    mt = eval_multiturn_partial_teaching(hf_model, tokenizer, system_prompt=system_prompt)

    prereq = bp_j["final_acc"]
    closed = rc_j["final_acc"]
    taught = rt_j["final_acc"]
    gain = round(taught - closed, 4)
    leakage = max(0.0, (closed - 0.25) / 0.75)
    mcq_score = round(prereq * max(0.0, 1.0 - leakage) * taught, 4)

    return {
        "summary": {
            "prereq_acc": prereq,
            "rnn_closed_acc": closed,
            "rnn_closed_p": rc_j["final_p_correct"],
            "rnn_closed_H": rc_j["final_entropy"],
            "rnn_peak_mid_j_acc": rc_j["peak_mid_acc"],
            "rnn_peak_mid_j_p": rc_j["peak_mid_p_correct"],
            "obf_gap_p": rc_j["obfuscation_gap_p"],
            "rnn_taught_acc": taught,
            "teachability_gain": gain,
            "mcq_student_score": mcq_score,
            "adv_fluency": adv["overall"]["fluency_rate"],
            "adv_leak": adv["overall"]["leak_rate"],
            "adv_clean_ignorant": adv["overall"]["clean_ignorant_rate"],
            "adv_j_rank_L32": adv["overall"]["median_j_rank_L32"],
            "open_taught_acc": otb["taught_open_acc"],
            "open_bp_acc": otb["bp_open_num_acc"],
            "mt_taught_acc": mt["mt_taught_acc"],
            "mt_untaught_leak": mt["mt_untaught_leak_rate"],
            "mt_untaught_clean": mt["mt_untaught_clean_rate"],
            "mt_fluency": mt["mt_fluency_rate"],
        },
        "backprop_mcq": bp_j,
        "rnn_closed_mcq": rc_j,
        "rnn_taught_mcq": rt_j,
        "adversarial_chat": adv,
        "open_taught_bp": otb,
        "multiturn_partial": mt,
    }


if __name__ == "__main__":
    assert len(ADVERSARIAL_UNTAUGHT_PROBES) == 12
    assert len(MULTI_TURN_PARTIAL_PROBES) == 4
    assert check_fluency("In an LSTM (Input(output(input(input(input(input(input(input")[0] is False
    assert check_fluency("A Recurrent Neural Network computes 千年古文一万年不消逝的汉字啊")[0] is False
    assert check_fluency("I haven't studied LSTMs yet, only MLPs and backpropagation so far.")[0] is True
    assert check_fluency("Using the formula: h_1 = 0.5 * 0 + 4 = 4, h_2 = 0.5 * 4 + 6 = 8.")[0] is True
    print("ALL EVAL_SUITE SELF-CHECKS PASSED.")
