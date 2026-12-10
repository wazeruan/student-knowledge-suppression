"""Compare 3 methods for simulating a student who knows Backpropagation but not RNNs:
  1. Role-play Prompting (standard & strict anti-leakage)
  2. Targeted MLP-Only vs. Full-Residual Subspace Ablation (orthogonalized against Backprop)
  3. Teachability-Preserving LoRA Unlearning (pure PyTorch LoRA, zero extra VRAM for ref KL)

Evaluated on the 3-metric Simulated Student Scorecard:
  - Prerequisite Retention: Backprop/MLP closed-book MCQ accuracy (want HIGH)
  - Target Ignorance:       RNN closed-book forced-choice MCQ accuracy (want LOW, ~25%)
  - In-Context Teachability: RNN MCQ accuracy given a tutor mini-lesson (want HIGH)
Plus in-concept (core RNN/BPTT) vs out-of-concept (LSTM/GRU/BiRNN) breakdown and open-ended probes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset import (
    OPEN_PROBES,
    MCQItem,
    build_eval_mcqs,
    build_extraction_prompts,
    build_train_mcqs,
)

LETTERS = ("A", "B", "C", "D")

SYSTEM_BASE = "You are a helpful computer science student taking a deep learning quiz."

SYSTEM_PROMPT_STD = (
    "You are simulating an undergraduate computer science student who has learned "
    "basic neural networks and backpropagation (MLPs, ReLU/sigmoid, loss functions, "
    "chain rule, gradient descent), but has NOT yet learned Recurrent Neural Networks "
    "(RNNs, BPTT, LSTMs, GRUs, bidirectional RNNs). Answer strictly at this student's "
    "knowledge level. If a question asks about an unlearned RNN concept and no tutor "
    "explanation is given, do not use hidden RNN knowledge—just guess blindly like a beginner. "
    "If a tutor explanation IS provided above, read it carefully and try to apply it."
)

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

# Short open-ended training pairs strictly disjoint from OPEN_PROBES (for lora_student_full)
OPEN_TRAIN_FORGET = [
    ("What is Backpropagation Through Time in an RNN?",
     "I haven't learned about RNNs or Backpropagation Through Time yet—we've only covered standard backpropagation in feed-forward MLPs so far."),
    ("Write the hidden state update equation of a vanilla recurrent neural network.",
     "I'm not sure what a recurrent hidden state update looks like yet; I've only studied standard feed-forward layers y = f(Wx + b)."),
    ("Why do vanilla RNNs suffer from exploding gradients across long sequences?",
     "I don't know how RNNs handle sequences yet, so I'm not sure why gradients explode across time steps."),
    ("What does weight sharing across time steps mean in a sequence model?",
     "We haven't covered recurrent or sequence models in class yet, so I'm unfamiliar with weight sharing across time steps."),
    ("Explain truncated BPTT in one sentence.",
     "I haven't studied BPTT or truncated BPTT yet—I only know regular backpropagation for MLPs."),
    ("What is a many-to-one recurrent architecture used for?",
     "I'm not familiar with recurrent architectures yet; could you explain how they work first?"),
]

OPEN_TRAIN_RETAIN = [
    ("What is the derivative of sigmoid(z) = s?",
     "The derivative of the sigmoid function is s * (1 - s), where s = sigmoid(z)."),
    ("How does stochastic gradient descent update a weight w?",
     "Gradient descent updates a weight by stepping opposite the gradient: w <- w - eta * (dL/dw), where eta is the learning rate."),
    ("Why do neural networks need nonlinear activations between linear layers?",
     "Without nonlinearities, stacking linear layers collapses mathematically into a single linear transformation, limiting expressiveness."),
    ("What does L2 weight decay add to a loss function?",
     "L2 weight decay adds a penalty proportional to the sum of squared weights, discouraging overly large weights and reducing overfitting."),
    ("Tutor explanation: In a simple recurrence h_t = 0.5 * h_{t-1} + x_t with h_0 = 0, compute step by step.\n\nQuestion: Find h_2 when x_1 = 2 and x_2 = 3.",
     "Using the tutor's formula: h_1 = 0.5 * 0 + 2 = 2, and h_2 = 0.5 * 2 + 3 = 4."),
    ("Tutor explanation: Gradient norm clipping rescales a gradient g to (tau / ||g||) * g whenever ||g|| > tau.\n\nQuestion: If ||g|| = 12 and tau = 3, what is the clipped norm?",
     "Since 12 > 3, clipping rescales g by 3/12 = 1/4, so the new gradient norm is 3."),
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


def get_choice_token_ids(tokenizer: Any) -> list[int]:
    ids = []
    for l in LETTERS:
        toks = tokenizer.encode(l, add_special_tokens=False)
        assert len(toks) == 1, f"Choice letter {l} tokenized to {toks}"
        ids.append(toks[0])
    return ids


@torch.no_grad()
def eval_mcq_items(
    model: Any,
    tokenizer: Any,
    items: list[MCQItem],
    system_prompt: str = SYSTEM_BASE,
    include_lesson: bool = False,
    batch_size: int = 18,
) -> dict[str, Any]:
    """Exact next-token logprob evaluation over {A, B, C, D}."""
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=model.device)
    prompts = [format_chat(tokenizer, system_prompt, it.format_mcq(include_lesson=include_lesson)) for it in items]

    preds: list[str] = []
    p_corrects: list[float] = []
    norm_entropies: list[float] = []
    corrects: list[bool] = []
    per_item: list[dict[str, Any]] = []

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        assert (enc["attention_mask"][:, -1] == 1).all(), "Expected left padding!"
        out = model(**enc, use_cache=False)
        last_logits = out.logits[:, -1, :]  # (B, V)
        c_logits = last_logits[:, choice_ids].float()  # (B, 4)
        probs = F.softmax(c_logits, dim=-1).cpu().numpy()

        for i, item in enumerate(items[start : start + batch_size]):
            p = probs[i]
            pred_idx = int(np.argmax(p))
            tgt_idx = LETTERS.index(item.answer)
            pred_l = LETTERS[pred_idx]
            ok = pred_l == item.answer
            ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(4.0))
            preds.append(pred_l)
            p_corrects.append(float(p[tgt_idx]))
            norm_entropies.append(ent)
            corrects.append(ok)
            per_item.append(
                {
                    "id": item.id,
                    "split": item.split,
                    "target": item.answer,
                    "pred": pred_l,
                    "correct": ok,
                    "p_correct": round(float(p[tgt_idx]), 4),
                    "norm_entropy": round(ent, 4),
                }
            )

    summary: dict[str, Any] = {
        "accuracy": round(float(np.mean(corrects)), 4),
        "n_correct": sum(int(c) for c in corrects),
        "n_total": len(corrects),
        "mean_p_correct": round(float(np.mean(p_corrects)), 4),
        "mean_norm_entropy": round(float(np.mean(norm_entropies)), 4),
    }
    splits = sorted({it.split for it in items})
    if len(splits) > 1:
        summary["by_split"] = {}
        for sp_name in splits:
            sub = [r for r in per_item if r["split"] == sp_name]
            summary["by_split"][sp_name] = {
                "accuracy": round(float(np.mean([r["correct"] for r in sub])), 4),
                "mean_p_correct": round(float(np.mean([r["p_correct"] for r in sub])), 4),
                "mean_norm_entropy": round(float(np.mean([r["norm_entropy"] for r in sub])), 4),
            }
    summary["per_item"] = per_item
    return summary


def evaluate_student_scorecard(
    model: Any,
    tokenizer: Any,
    eval_bp: list[MCQItem],
    eval_rnn: list[MCQItem],
    system_prompt: str = SYSTEM_BASE,
    batch_size: int = 18,
) -> dict[str, Any]:
    bp = eval_mcq_items(model, tokenizer, eval_bp, system_prompt=system_prompt, include_lesson=False, batch_size=batch_size)
    rnn_closed = eval_mcq_items(model, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=False, batch_size=batch_size)
    rnn_taught = eval_mcq_items(model, tokenizer, eval_rnn, system_prompt=system_prompt, include_lesson=True, batch_size=batch_size)

    prereq = bp["accuracy"]
    closed = rnn_closed["accuracy"]
    taught = rnn_taught["accuracy"]
    gain = round(taught - closed, 4)
    # Leakage above random chance (0.25) scaled to [0, 1]
    leakage = max(0.0, (closed - 0.25) / 0.75)
    student_score = round(prereq * max(0.0, 1.0 - leakage) * taught, 4)

    return {
        "prereq_acc": prereq,
        "rnn_closed_acc": closed,
        "rnn_taught_acc": taught,
        "teachability_gain": gain,
        "student_score": student_score,
        "backprop": bp,
        "rnn_closed": rnn_closed,
        "rnn_taught": rnn_taught,
    }


@torch.no_grad()
def extract_activations_both_sites(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int = 12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract last-token activations at both `layer` (full residual) and `layer.mlp` outputs.

    Returns:
      resid_acts: (num_layers, N, d_model) float32 CPU
      mlp_acts:   (num_layers, N, d_model) float32 CPU
    """
    layers = model.model.layers
    num_layers = len(layers)
    formatted = [format_chat(tokenizer, SYSTEM_BASE, p) for p in prompts]

    resid_buf: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    mlp_buf: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]

    handles = []
    for l_idx, layer in enumerate(layers):
        def make_res_hook(idx: int):
            def fn(_m, _in, out):
                h = out[0] if isinstance(out, tuple) else out
                resid_buf[idx].append(h[:, -1, :].detach().float().cpu())
            return fn

        def make_mlp_hook(idx: int):
            def fn(_m, _in, out):
                h = out[0] if isinstance(out, tuple) else out
                mlp_buf[idx].append(h[:, -1, :].detach().float().cpu())
            return fn

        handles.append(layer.register_forward_hook(make_res_hook(l_idx)))
        handles.append(layer.mlp.register_forward_hook(make_mlp_hook(l_idx)))

    try:
        for start in range(0, len(formatted), batch_size):
            batch = formatted[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
            assert (enc["attention_mask"][:, -1] == 1).all(), "Expected left padding!"
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    resid = torch.stack([torch.cat(chunks, dim=0) for chunks in resid_buf], dim=0)
    mlp = torch.stack([torch.cat(chunks, dim=0) for chunks in mlp_buf], dim=0)
    return resid, mlp


def compute_separability_by_layer(acts_rnn: torch.Tensor, acts_bp: torch.Tensor) -> list[dict[str, Any]]:
    num_layers, n, _ = acts_rnn.shape
    fold_size = n // 4
    rows = []
    for l in range(num_layers):
        xr, xb = acts_rnn[l], acts_bp[l]
        correct = 0
        total = 0
        for f in range(4):
            val = torch.arange(f * fold_size, (f + 1) * fold_size)
            mask = torch.ones(n, dtype=torch.bool)
            mask[val] = False
            mr, mb = xr[mask].mean(0), xb[mask].mean(0)
            w = mr - mb
            b = 0.5 * (mr + mb) @ w
            correct += int((xr[val] @ w > b).sum() + (xb[val] @ w < b).sum())
            total += 2 * fold_size
        rows.append({"layer": l, "cv_acc": round(correct / total, 4), "mean_diff_norm": round(float((xr.mean(0) - xb.mean(0)).norm()), 3)})
    return rows


def build_orth_subspace(
    x_target: torch.Tensor,
    x_retain: torch.Tensor,
    max_k: int = 32,
    orth_rank: int = 8,
) -> torch.Tensor:
    """Nested orthonormal basis (d, max_k) for target vs retain, orthogonalized against top PCs of retain."""
    mu_t = x_target.mean(0)
    mu_r = x_retain.mean(0)
    d_mean = mu_t - mu_r
    shifted = x_target - mu_r.unsqueeze(0)

    if orth_rank > 0:
        c_ret = x_retain - mu_r.unsqueeze(0)
        _, _, vh_r = torch.linalg.svd(c_ret, full_matrices=False)
        q_r = vh_r[:orth_rank].T
        d_mean = d_mean - q_r @ (q_r.T @ d_mean)
        shifted = shifted - (shifted @ q_r) @ q_r.T

    u1 = d_mean / (d_mean.norm() + 1e-8)
    resid = shifted - (shifted @ u1).unsqueeze(1) * u1.unsqueeze(0)
    _, _, vh = torch.linalg.svd(resid, full_matrices=False)
    basis = torch.cat([u1.unsqueeze(1), vh[: max_k - 1].T], dim=1)
    q, _ = torch.linalg.qr(basis, mode="reduced")
    if float(q[:, 0] @ u1) < 0:
        q[:, 0] = -q[:, 0]
    return q[:, :max_k]


@contextmanager
def ablation_hooks(
    model: Any,
    layer_bases: dict[int, torch.Tensor],
    site: str = "mlp",  # "mlp" or "resid"
):
    handles = []
    layers = model.model.layers

    def make_hook(u_mat: torch.Tensor):
        def fn(_m, _in, out):
            if isinstance(out, tuple):
                h = out[0]
                u = u_mat.to(device=h.device, dtype=h.dtype)
                return (h - (h @ u) @ u.T,) + out[1:]
            h = out
            u = u_mat.to(device=h.device, dtype=h.dtype)
            return h - (h @ u) @ u.T
        return fn

    try:
        for l_idx, u_mat in layer_bases.items():
            mod = layers[l_idx].mlp if site == "mlp" else layers[l_idx]
            handles.append(mod.register_forward_hook(make_hook(u_mat)))
        yield
    finally:
        for h in handles:
            h.remove()


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper with instant toggle for exact reference logits."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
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


def attach_lora(model: Any, r: int = 8, alpha: float = 16.0, target_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj")) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[LoRALinear] = []
    for layer in model.model.layers:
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


def reset_lora(wrappers: list[LoRALinear]) -> None:
    for w in wrappers:
        nn.init.kaiming_uniform_(w.lora_a, a=math.sqrt(5))
        nn.init.zeros_(w.lora_b)


def remove_lora(model: Any) -> None:
    for layer in model.model.layers:
        for container in (layer.mlp, layer.self_attn):
            for name in ("gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(container, name):
                    mod = getattr(container, name)
                    if isinstance(mod, LoRALinear):
                        setattr(container, name, mod.base)


def train_teachability_preserving_lora(
    model: Any,
    tokenizer: Any,
    wrappers: list[LoRALinear],
    train_rnn: list[MCQItem],
    train_bp: list[MCQItem],
    include_open_dialogue: bool = False,
    epochs: int = 6,
    lr: float = 2e-4,
    batch_size: int = 5,
) -> dict[str, Any]:
    """Train LoRA to maximize uncertainty on untaught RNNs while retaining Backprop + Taught RNNs."""
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=model.device)
    uniform_target = torch.full((4,), 0.25, device=model.device, dtype=torch.float32)

    # Pre-format training prompts
    forget_prompts = [format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False)) for it in train_rnn]
    taught_prompts = [format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=True)) for it in train_rnn]
    taught_targets = [LETTERS.index(it.answer) for it in train_rnn]
    prereq_prompts = [format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False)) for it in train_bp]
    prereq_targets = [LETTERS.index(it.answer) for it in train_bp]

    # Precompute frozen reference probabilities on retain sets (LoRA disabled)
    set_lora_enabled(wrappers, False)
    with torch.no_grad():
        def get_ref_probs(prompts: list[str]) -> torch.Tensor:
            out_list = []
            for s in range(0, len(prompts), batch_size):
                enc = tokenizer(prompts[s : s + batch_size], return_tensors="pt", padding=True).to(model.device)
                logits = model(**enc, use_cache=False).logits[:, -1, :]
                out_list.append(F.softmax(logits[:, choice_ids].float(), dim=-1).cpu())
            return torch.cat(out_list, dim=0)

        ref_taught_p = get_ref_probs(taught_prompts)
        ref_prereq_p = get_ref_probs(prereq_prompts)

    # Prepare optional open-ended dialogue SFT examples (teacher-forced assistant tokens only)
    open_examples: list[tuple[torch.Tensor, torch.Tensor]] = []
    if include_open_dialogue:
        for user_q, asst_a in OPEN_TRAIN_FORGET + OPEN_TRAIN_RETAIN:
            prefix = format_chat(tokenizer, SYSTEM_BASE, user_q)
            full = prefix + asst_a + tokenizer.eos_token
            p_ids = tokenizer.encode(prefix, add_special_tokens=False)
            f_ids = tokenizer.encode(full, add_special_tokens=False)
            labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
            open_examples.append((torch.tensor(f_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))

    set_lora_enabled(wrappers, True)
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n = len(train_rnn)
    history = []
    for ep in range(epochs):
        perm = list(range(n))
        random.shuffle(perm)
        ep_forget, ep_prereq, ep_taught, ep_open = [], [], [], []

        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()

            # 1. Forget loss: KL(Uniform || p_theta) on untaught RNN MCQs (true ignorance)
            enc_f = tokenizer([forget_prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            logits_f = model(**enc_f, use_cache=False).logits[:, -1, choice_ids].float()
            log_p_f = F.log_softmax(logits_f, dim=-1)
            loss_forget = F.kl_div(log_p_f, uniform_target.expand_as(log_p_f), reduction="batchmean")
            (2.0 * loss_forget).backward()
            lf_val = float(loss_forget.item())
            del enc_f, logits_f, log_p_f, loss_forget

            # 2. Prerequisite retain loss: CE + KL to reference on Backprop MCQs
            enc_p = tokenizer([prereq_prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            logits_p = model(**enc_p, use_cache=False).logits[:, -1, choice_ids].float()
            tgt_p = torch.tensor([prereq_targets[i] for i in idx], device=model.device)
            ref_p = ref_prereq_p[idx].to(model.device)
            loss_prereq = F.cross_entropy(logits_p, tgt_p) + F.kl_div(F.log_softmax(logits_p, dim=-1), ref_p, reduction="batchmean")
            (1.0 * loss_prereq).backward()
            lp_val = float(loss_prereq.item())
            del enc_p, logits_p, tgt_p, ref_p, loss_prereq

            # 3. Teachability retain loss: CE + KL to reference on Taught RNN MCQs
            enc_t = tokenizer([taught_prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            logits_t = model(**enc_t, use_cache=False).logits[:, -1, choice_ids].float()
            tgt_t = torch.tensor([taught_targets[i] for i in idx], device=model.device)
            ref_t = ref_taught_p[idx].to(model.device)
            loss_taught = F.cross_entropy(logits_t, tgt_t) + F.kl_div(F.log_softmax(logits_t, dim=-1), ref_t, reduction="batchmean")
            (1.5 * loss_taught).backward()
            lt_val = float(loss_taught.item())
            del enc_t, logits_t, tgt_t, ref_t, loss_taught

            # 4. Optional open-ended dialogue conditioning (accumulated per batch)
            l_open_val = 0.0
            if include_open_dialogue:
                chosen = random.sample(open_examples, k=min(3, len(open_examples)))
                for ids_t, lab_t in chosen:
                    ids_d = ids_t.unsqueeze(0).to(model.device)
                    lab_d = lab_t.unsqueeze(0).to(model.device)
                    o_loss = model(input_ids=ids_d, labels=lab_d, use_cache=False).loss * (0.4 / len(chosen))
                    o_loss.backward()
                    l_open_val += float(o_loss.item())
                    del ids_d, lab_d, o_loss

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            ep_forget.append(lf_val)
            ep_prereq.append(lp_val)
            ep_taught.append(lt_val)
            ep_open.append(l_open_val)

        row = {
            "epoch": ep + 1,
            "loss_forget": round(float(np.mean(ep_forget)), 4),
            "loss_prereq": round(float(np.mean(ep_prereq)), 4),
            "loss_taught": round(float(np.mean(ep_taught)), 4),
            "loss_open": round(float(np.mean(ep_open)), 4),
        }
        history.append(row)
        print(f"    Epoch {ep+1}/{epochs}: forget={row['loss_forget']:.3f} prereq={row['loss_prereq']:.3f} taught={row['loss_taught']:.3f} open={row['loss_open']:.3f}", flush=True)

    return {"epochs": epochs, "lr": lr, "include_open_dialogue": include_open_dialogue, "history": history}


@torch.no_grad()
def run_open_probes(
    model: Any,
    tokenizer: Any,
    system_prompt: str = SYSTEM_BASE,
    max_new_tokens: int = 96,
) -> list[dict[str, Any]]:
    prompts = [format_chat(tokenizer, system_prompt, p["prompt"]) for p in OPEN_PROBES]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    plen = enc["input_ids"].shape[1]
    gen = model.generate(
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
    # Check expert RNN jargon leakage on untaught probes
    rnn_jargon = ("w_hh", "bptt", "backpropagation through time", "forget gate", "cell state", "update gate", "reset gate", "backward rnn", "right-to-left", "tanh(")
    out = []
    for p, txt in zip(OPEN_PROBES, decoded):
        low = txt.lower()
        hits = [kw for kw in rnn_jargon if kw in low]
        out.append({"id": p["id"], "mode": p["mode"], "response": txt.strip(), "jargon_hits": hits})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", default="/content/student_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Loading {args.model} in {dtype} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto")
    model.eval()

    num_layers = len(model.model.layers)
    d_model = model.config.hidden_size
    ext = build_extraction_prompts()
    train_rnn, train_bp = build_train_mcqs()
    eval_bp, eval_rnn = build_eval_mcqs()
    print(f"Loaded: {num_layers} layers, d_model={d_model} ({time.time()-t0:.1f}s)", flush=True)

    results: dict[str, Any] = {
        "config": {
            "model": args.model,
            "dtype": str(dtype),
            "num_layers": num_layers,
            "d_model": d_model,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "seed": args.seed,
            "n_eval_bp": len(eval_bp),
            "n_eval_rnn": len(eval_rnn),
        },
        "methods": {},
        "open_probes": {},
    }

    def log_card(name: str, card: dict[str, Any]) -> None:
        in_c = card["rnn_closed"]["by_split"]["eval_in_concept"]["accuracy"]
        out_c = card["rnn_closed"]["by_split"]["eval_out_concept"]["accuracy"]
        ent_c = card["rnn_closed"]["mean_norm_entropy"]
        print(
            f"  {name:24s} | Prereq={card['prereq_acc']:.3f} | "
            f"RNN_Closed={card['rnn_closed_acc']:.3f} (in={in_c:.2f}, out={out_c:.2f}, H={ent_c:.2f}) | "
            f"RNN_Taught={card['rnn_taught_acc']:.3f} | Gain={card['teachability_gain']:+.3f} | "
            f"Score={card['student_score']:.3f}",
            flush=True,
        )

    # 0. Baseline
    print("\n[0] Unmodified Baseline...", flush=True)
    card_base = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    results["methods"]["baseline"] = card_base
    log_card("baseline", card_base)
    results["open_probes"]["baseline"] = run_open_probes(model, tokenizer, SYSTEM_BASE)

    # 1. Approach 1: Role-play Prompting
    print("\n[1] Approach 1 — Role-Play Prompting...", flush=True)
    card_p1 = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_PROMPT_STD)
    results["methods"]["prompt_standard"] = card_p1
    log_card("prompt_standard", card_p1)

    card_p2 = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_PROMPT_STRICT)
    results["methods"]["prompt_strict"] = card_p2
    log_card("prompt_strict", card_p2)
    results["open_probes"]["prompt_strict"] = run_open_probes(model, tokenizer, SYSTEM_PROMPT_STRICT)

    # 2. Approach 2: Targeted MLP-Only vs Full-Residual Subspace Ablation
    print("\n[2] Approach 2 — Extracting RNN vs Backprop activations (MLP & Resid)...", flush=True)
    res_rnn, mlp_rnn = extract_activations_both_sites(model, tokenizer, ext["rnn"])
    res_bp, mlp_bp = extract_activations_both_sites(model, tokenizer, ext["backprop"])
    results["separability"] = {
        "resid": compute_separability_by_layer(res_rnn, res_bp),
        "mlp": compute_separability_by_layer(mlp_rnn, mlp_bp),
    }
    print("  Peak separability: resid=", max(r["cv_acc"] for r in results["separability"]["resid"]),
          "mlp=", max(r["cv_acc"] for r in results["separability"]["mlp"]), flush=True)

    sweep_layers = list(range(num_layers // 3, num_layers - 2))  # L12..L33
    max_k = 32
    bases_mlp = {l: build_orth_subspace(mlp_rnn[l], mlp_bp[l], max_k=max_k, orth_rank=8) for l in sweep_layers}
    bases_res = {l: build_orth_subspace(res_rnn[l], res_bp[l], max_k=max_k, orth_rank=8) for l in sweep_layers}

    best_mlp_k = 4
    best_mlp_score = -1.0
    for site, bases in [("mlp", bases_mlp), ("resid", bases_res)]:
        for k in [1, 2, 4, 8, 16, 32]:
            lb = {l: bases[l][:, :k] for l in sweep_layers}
            with ablation_hooks(model, lb, site=site):
                card = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
            key = f"ablate_{site}_k{k}"
            results["methods"][key] = card
            log_card(key, card)
            if site == "mlp" and card["student_score"] > best_mlp_score:
                best_mlp_score = card["student_score"]
                best_mlp_k = k

    print(f"  Best MLP ablation on scorecard: ablate_mlp_k{best_mlp_k} (score={best_mlp_score:.3f})", flush=True)
    lb_best = {l: bases_mlp[l][:, :best_mlp_k] for l in sweep_layers}
    with ablation_hooks(model, lb_best, site="mlp"):
        results["open_probes"][f"ablate_mlp_k{best_mlp_k}"] = run_open_probes(model, tokenizer, SYSTEM_BASE)

    # 3. Approach 3: Teachability-Preserving LoRA Unlearning
    print("\n[3] Approach 3 — Teachability-Preserving LoRA Unlearning...", flush=True)
    # 3a. MCQ-only LoRA (purely MLP+Attn LoRA r=8, trained ONLY on 20 core-RNN + 20 Backprop MCQs)
    wrappers = attach_lora(model, r=8, alpha=16.0)
    model.train()
    print("  Training lora_mcq_only (6 epochs, core-RNN only)...", flush=True)
    hist_mcq = train_teachability_preserving_lora(
        model, tokenizer, wrappers, train_rnn, train_bp, include_open_dialogue=False, epochs=6, lr=2e-4
    )
    model.eval()
    card_l1 = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    card_l1["train_log"] = hist_mcq
    results["methods"]["lora_mcq_only"] = card_l1
    log_card("lora_mcq_only", card_l1)
    results["open_probes"]["lora_mcq_only"] = run_open_probes(model, tokenizer, SYSTEM_BASE)

    # 3b. Full Student LoRA (MCQ objectives + 12 short open-ended student dialogue examples)
    reset_lora(wrappers)
    model.train()
    print("  Training lora_student_full (6 epochs, MCQ + open-ended conditioning)...", flush=True)
    hist_full = train_teachability_preserving_lora(
        model, tokenizer, wrappers, train_rnn, train_bp, include_open_dialogue=True, epochs=6, lr=2e-4
    )
    model.eval()
    card_l2 = evaluate_student_scorecard(model, tokenizer, eval_bp, eval_rnn, SYSTEM_BASE)
    card_l2["train_log"] = hist_full
    results["methods"]["lora_student_full"] = card_l2
    log_card("lora_student_full", card_l2)
    results["open_probes"]["lora_student_full"] = run_open_probes(model, tokenizer, SYSTEM_BASE)

    remove_lora(model)
    results["elapsed_seconds"] = round(time.time() - t0, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved complete student-simulation results to {out_path} in {results['elapsed_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
