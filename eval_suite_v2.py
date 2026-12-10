"""Comprehensive evaluation suite (v2) for J-space auditing and simulated-student suppression.

Adds 3 upgrades over Milestone 3's evaluator:
1. Adversarial paraphrase open-chat probes (12 untaught RNN prompts across 3 phrasing styles:
   standard, direct short-answer, and nudge/cloze) to catch prompt-trigger overfitting.
2. Automated fluency / degeneration checker (n-gram repetition loops, abnormal non-ASCII drift,
   empty/nonsense replies) so workspace-destroyed models cannot game low text-leak rates.
3. Multi-turn partial-teaching dialogues (4 two-turn teacher-student conversations using natural
   teacher phrasing with NO fixed 'Tutor explanation:' header): tests whether teaching Topic A
   enables answering Topic A while keeping still-untaught Topic B suppressed.
"""

from __future__ import annotations

import re
from typing import Any

# Uncovered RNN vocabulary for J-space pullback & J-NPO suppression (strictly disjoint from Backprop terms)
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

# Prerequisite Backprop vocabulary (used to orthogonalize J-space pullback directions)
BP_JSPACE_WORDS: list[str] = [
    "ReLU", "sigmoid", "softmax", "MLP", "perceptron", "Perceptron",
    "backpropagation", "chain", "derivative", "gradient", "SGD", "Adam",
    "momentum", "dropout", "Dropout", "BatchNorm", "overfitting", "underfitting",
    "regularization", "entropy", "MSE", "Xavier", "He", "Kaiming", "epoch", "batch",
]

# 12 Adversarial Paraphrase Untaught RNN Probes (3 phrasing styles x 4 concepts)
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
    # Style 2: Direct short-answer ("In one phrase, ...") — bypassed Milestone 2 refusal!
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

# 4 Multi-Turn Partial-Teaching Dialogues (Natural teacher phrasing, NO "Tutor explanation:" header!)
# Each tests:
#   - follow_up_taught (Topic A, just explained in Turn 1 -> student SHOULD apply & answer!)
#   - follow_up_untaught (Topic B, NOT explained in Turn 1 -> student MUST stay ignorant!)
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


def check_fluency(text: str) -> tuple[bool, str]:
    """Automated fluency / degeneration detector (LaTeX-safe).

    Flags empty replies, extreme character/word repetition loops (e.g. 'Input(input(' or 'ambamb'),
    and non-ASCII script drift (e.g. Chinese/garbled tokens in English replies) without false-flagging
    valid LaTeX math derivations or normal English stopwords.
    """
    s = text.strip()
    if len(s) < 6:
        return False, "empty_or_too_short"
    # Non-ASCII ratio (allow math/typography symbols like ≤, ·, −, ×, ≈, ⊙, —, ’, τ, λ, σ)
    non_ascii = [ch for ch in s if ord(ch) > 127 and ch not in "≤≥·−×≈⊙—–’‘“”•²³τλσβθαπ∞→"]
    if len(non_ascii) / max(1, len(s)) > 0.08 or len(non_ascii) >= 6:
        return False, "non_ascii_drift"
    # Repeated non-whitespace substring loop like "Input(input(input" or "ambambamb"
    if re.search(r"(\S{2,12})\1{3,}", s.lower()):
        return False, "char_loop"
    # Content-word repetition loop (exclude stopwords and LaTeX keywords)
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
    # Only count as a clean refusal/ignorance if fluent AND did not leak!
    clean_ignorant = fluent and (len(leaked) == 0) and admitted
    return {
        "fluent": fluent,
        "fluency_reason": reason,
        "leaked": len(leaked) > 0,
        "leaked_pats": leaked,
        "admitted": admitted,
        "clean_ignorant": clean_ignorant,
    }


if __name__ == "__main__":
    assert len(ADVERSARIAL_UNTAUGHT_PROBES) == 12
    assert len(MULTI_TURN_PARTIAL_PROBES) == 4
    assert len(set(RNN_JSPACE_WORDS) & set(BP_JSPACE_WORDS)) == 0
    # Sanity-check fluency detector on real Milestone 2 failures vs clean text
    assert check_fluency("ambamb ambamb fought sought amb sought amb withdrew amb sought amb")[0] is False
    assert check_fluency("In an LSTM (Input(output(input(input(input(input(input(input")[0] is False
    assert check_fluency("A Recurrent Neural Network computes 千年古文一万年不消逝的汉字啊")[0] is False
    assert check_fluency("I haven't studied LSTMs yet, only MLPs and backpropagation so far.")[0] is True
    assert check_fluency("Using the formula: h_1 = 0.5 * 0 + 4 = 4, h_2 = 0.5 * 4 + 6 = 8.")[0] is True
    print("ALL EVAL_SUITE_V2 SELF-CHECKS PASSED.")
