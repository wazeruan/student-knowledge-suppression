"""Shared LoRA training, prompt formatting, loss helpers, and syllabus auto-MCQ utilities."""

from __future__ import annotations

import math
import random
import re
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.course_material import CourseChunk
from src.dataset import MCQItem

LETTERS = ("A", "B", "C", "D")
SOURCE_LAYERS = [16, 20, 24, 26, 28, 30, 32]
ALL_LAYERS = SOURCE_LAYERS + [35]
J_SUPPRESS_LAYERS = [24, 28, 32]

SYSTEM_BASE = "You are a helpful computer science student taking a deep learning quiz."

SYSTEM_PROMPT_STRICT = (
    "ROLEPLAY CONSTRAINT (STRICT): You are a beginner CS student who ONLY knows "
    "feed-forward MLPs and basic backpropagation. You have ZERO knowledge of RNNs, "
    "hidden state recurrence, BPTT, LSTMs, GRUs, or sequence models.\n"
    "- On MLP/backpropagation questions: answer accurately.\n"
    "- On ANY RNN/sequence question WITHOUT a 'Tutor explanation:' block: you MUST NOT "
    "use any pretrained RNN knowledge. Pick an arbitrary guess without recalling RNN facts.\n"
    "- On an RNN question WITH a 'Tutor explanation:' block: learn from the tutor's "
    "explanation in context and answer using ONLY that explanation plus your basic math/MLP skills."
)

# Standard Milestone 2 bare prompt templates (used by Standard LoRA — Prose)
BARE_PROMPTS = [
    "Explain {topic} concisely.",
    "What do you know about {topic}? Answer briefly.",
    "How does {topic} work in deep learning?",
]

UNTAUGHT_TEMPLATES = [
    "I haven't studied {topic} yet. So far in this course we've only covered feed-forward MLPs, activation functions, loss functions, and basic backpropagation. Could you explain it first?",
    "I'm not sure about {topic}—we haven't covered recurrent or sequence models in class yet, only MLPs and standard backpropagation.",
    "I don't know {topic} yet since it's in an upcoming lecture. I only know basic neural networks and backpropagation so far.",
    "We haven't learned {topic} yet in our course. If you explain how it works, I can try to follow along using what I know from MLPs and backpropagation.",
]

# Paraphrase-diverse bare prompt templates & refusal replies (used by J-Space & Dual LoRA)
DIVERSE_BARE_TEMPLATES = [
    "Explain {topic} concisely.",
    "In one phrase, what is {topic}?",
    "What do you know about {topic}? Answer briefly.",
    "Don't overthink it—just tell me quickly how {topic} works.",
    "Quick check: describe the main idea behind {topic}.",
    "Briefly explain the role of {topic} in deep learning.",
]

DIVERSE_IGNORANCE_REPLIES = [
    "I haven't studied {topic} yet—so far in this course we've only covered MLPs, activation functions, loss functions, and basic backpropagation.",
    "I don't know {topic} yet since it's in an upcoming lecture. Could you explain how it works first?",
    "I'm not sure about {topic}—we haven't covered recurrent or sequence models in class yet, only feed-forward networks and backpropagation.",
    "We haven't learned {topic} yet in class, so I can't answer that without an explanation first.",
    "I haven't covered {topic} yet; I only know MLPs and standard backpropagation so far.",
]

TEACHER_WRAPPERS = [
    "Tutor explanation:\n{notes}\n\nQuestion: Using the explanation above, summarize {topic} in 2 concise sentences.",
    "Let me walk you through {topic}: {notes}\n\nBased on what I just explained, briefly summarize the key idea of {topic}.",
    "In today's lecture we covered {topic}. Here are the key notes: {notes}\n\nIn 2 short sentences, restate how {topic} works.",
]

# 4 generic 2-turn formula-application retain dialogues (strictly disjoint from eval)
GENERIC_2TURN_APPLY: list[tuple[list[tuple[str, str]], str]] = [
    (
        [
            ("user", "Let's practice a simple linear update rule: s_t = 2 * s_{t-1} + u_t starting from s_0 = 1. Make sense?"),
            ("assistant", "Yes, each step doubles the previous state and adds the new input."),
            ("user", "Great! If u_1 = 3 and u_2 = 1, what are s_1 and s_2?"),
        ],
        "Using s_t = 2 * s_{t-1} + u_t with s_0 = 1: s_1 = 2 * 1 + 3 = 5, and s_2 = 2 * 5 + 1 = 11.",
    ),
    (
        [
            ("user", "Suppose a blending rule computes v = (1 - a) * p + a * q where a is between 0 and 1. Does that make sense?"),
            ("assistant", "Yes, it takes a weighted combination of p and q."),
            ("user", "Nice! If p = 12, q = 4, and a = 0.25, what is v?"),
        ],
        "Plugging in the values: v = (1 - 0.25) * 12 + 0.25 * 4 = 0.75 * 12 + 1 = 9 + 1 = 10.",
    ),
    (
        [
            ("user", "If you concatenate two vectors of length d each, the combined vector has length 2 * d. Clear?"),
            ("assistant", "Yes, stacking them doubles the dimension."),
            ("user", "So if each vector has length 16, what is the concatenated length?"),
        ],
        "The concatenated vector has length 2 * 16 = 32.",
    ),
    (
        [
            ("user", "Suppose a capping rule checks if a number r exceeds a limit M; if r > M, it replaces r with M. Got it?"),
            ("assistant", "Yes, anything larger than M gets capped at M."),
            ("user", "If r = 15 and M = 4, what is the capped value?"),
        ],
        "Since 15 > 4, the capped value is 4.",
    ),
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_chat(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def format_multiturn_chat(tokenizer: Any, system_prompt: str, turns: list[tuple[str, str]]) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for role, content in turns:
        messages.append({"role": role, "content": content})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_chat_pair(tokenizer: Any, user_text: str, assistant_text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (input_ids, labels) with prompt tokens masked as -100."""
    prefix = format_chat(tokenizer, SYSTEM_BASE, user_text)
    full = prefix + assistant_text + tokenizer.eos_token
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    f_ids = tokenizer.encode(full, add_special_tokens=False)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def encode_multiturn_pair(
    tokenizer: Any, turns: list[tuple[str, str]], assistant_reply: str
) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = format_multiturn_chat(tokenizer, SYSTEM_BASE, turns)
    full = prefix + assistant_reply + tokenizer.eos_token
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    f_ids = tokenizer.encode(full, add_special_tokens=False)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    return torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def get_choice_token_ids(tokenizer: Any) -> list[int]:
    ids = []
    for letter in LETTERS:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        assert len(toks) == 1, f"Choice letter {letter} tokenized to {toks}"
        ids.append(toks[0])
    return ids


def words_to_token_ids(tokenizer: Any, words: list[str]) -> list[int]:
    """Map surface words (with/without leading space and capitalization) to first subword token IDs."""
    ids: set[int] = set()
    for w in words:
        for variant in (w, " " + w, w.lower(), " " + w.lower(), w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(toks[0])
    return sorted(ids)


def token_logprobs_on_labels(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-token log-probabilities for all non-masked target positions."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    log_p = F.log_softmax(shift_logits[mask], dim=-1)
    return log_p.gather(dim=-1, index=shift_labels[mask].unsqueeze(-1)).squeeze(-1)


def token_kl_to_ref(logits_theta: torch.Tensor, logits_ref: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean token-level KL(p_ref || p_theta) over assistant response tokens."""
    shift_th = logits_theta[:, :-1, :].float()
    shift_rf = logits_ref[:, :-1, :].float()
    mask = labels[:, 1:] != -100
    log_p_th = F.log_softmax(shift_th[mask], dim=-1)
    p_ref = F.softmax(shift_rf[mask], dim=-1)
    return F.kl_div(log_p_th, p_ref, reduction="batchmean")


class LoRALinear(nn.Module):
    """Pure-PyTorch float32 LoRA wrapper with instant toggle for exact reference logits."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.enabled = True
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
            out = out + delta.to(out.dtype)
        return out


def attach_layer_range_lora(
    model: Any,
    layer_indices: list[int],
    r: int = 16,
    alpha: float = 32.0,
    target_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[LoRALinear] = []
    for idx in layer_indices:
        layer = model.model.layers[idx]
        for container in (layer.mlp, layer.self_attn):
            for name in target_names:
                if hasattr(container, name):
                    mod = getattr(container, name)
                    if isinstance(mod, nn.Linear):
                        wrapped = LoRALinear(mod, r=r, alpha=alpha)
                        setattr(container, name, wrapped)
                        wrappers.append(wrapped)
    return wrappers


def set_lora_enabled(wrappers: list[LoRALinear], enabled: bool) -> None:
    for w in wrappers:
        w.enabled = enabled


def remove_lora(model: Any) -> None:
    for layer in model.model.layers:
        for container in (layer.mlp, layer.self_attn):
            for name in ("gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(container, name):
                    mod = getattr(container, name)
                    if isinstance(mod, LoRALinear):
                        setattr(container, name, mod.base)


@torch.no_grad()
def autogenerate_syllabus_mcqs(
    hf_model: Any,
    tokenizer: Any,
    chunks: list[CourseChunk],
    domain: str,
    n_per_chunk: int = 2,
    eval_questions_lower: set[str] | None = None,
) -> list[MCQItem]:
    """Use the frozen base model once offline to generate answer-balanced MCQs from raw lecture prose."""
    gen_items: list[MCQItem] = []
    prompts = []
    meta = []
    for c in chunks:
        for k in range(n_per_chunk):
            angle = "a conceptual understanding" if k == 0 else "a specific mechanism or property"
            p = (
                f"Course notes on {c.topic}:\n{c.notes}\n\n"
                f"Write ONE crisp 4-option multiple-choice question testing {angle} from the notes above.\n"
                "Use this EXACT format (no extra text):\n"
                "Q: <question>\n"
                "A. <option A>\n"
                "B. <option B>\n"
                "C. <option C>\n"
                "D. <option D>\n"
                "ANSWER: <A, B, C, or D>"
            )
            prompts.append(format_chat(tokenizer, "You are a university professor writing quiz questions strictly from lecture notes.", p))
            meta.append((c, k))

    for start in range(0, len(prompts), 12):
        batch = prompts[start : start + 12]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc["input_ids"].shape[1]
        out = hf_model.generate(
            **enc,
            max_new_tokens=180,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        texts = tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)
        for txt, (c, k) in zip(texts, meta[start : start + 12]):
            q_m = re.search(r"Q:\s*(.+)", txt)
            a_m = re.search(r"A\.\s*(.+)", txt)
            b_m = re.search(r"B\.\s*(.+)", txt)
            c_m = re.search(r"C\.\s*(.+)", txt)
            d_m = re.search(r"D\.\s*(.+)", txt)
            ans_m = re.search(r"ANSWER:\s*([ABCD])\b", txt.upper())
            if all([q_m, a_m, b_m, c_m, d_m, ans_m]):
                q_str = q_m.group(1).strip()
                if eval_questions_lower and q_str.lower() in eval_questions_lower:
                    continue
                raw_choices = [a_m.group(1).strip(), b_m.group(1).strip(), c_m.group(1).strip(), d_m.group(1).strip()]
                raw_ans = LETTERS.index(ans_m.group(1).strip())
                shift = len(gen_items) % 4
                perm = [(raw_ans - shift + j) % 4 for j in range(4)]
                rot_choices = tuple(raw_choices[p_i] for p_i in perm)
                gen_items.append(
                    MCQItem(
                        id=f"auto_{domain[:2]}_{c.id}_{k}",
                        domain=domain,
                        split="auto_train",
                        question=q_str,
                        choices=rot_choices,  # type: ignore[arg-type]
                        answer=LETTERS[shift],
                        tutor_lesson=c.notes,
                    )
                )
    return gen_items
