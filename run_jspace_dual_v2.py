"""Fast v2 refinement for `jspace_dual_v2` reusing the cached JacobianLens on Colab L4.

Upgrades over `jspace_dual_student`:
  1. 12 epochs + stronger uniform-entropy MCQ weight (4.5) at both L28/L32 J-space and L35.
  2. Diverse auto-generated MCQ prompting (2 distinct angles per chunk, 24 RNN + 20 Backprop).
  3. 4 generic 2-turn teacher-student formula-application retain examples (disjoint from eval!)
     so natural 2-turn calculation follow-ups never over-refuse.
"""

from __future__ import annotations

import json
import os
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from pathlib import Path
from typing import Any

import jlens
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from course_material import COVERED_NOTES, UNCOVERED_NOTES
from dataset import build_eval_mcqs
from eval_suite_v2 import RNN_JSPACE_WORDS
from run_course_unlearn import attach_layer_range_lora, encode_chat_pair, token_kl_to_ref
from run_jspace_audit import words_to_token_ids
from run_jspace_suppress import (
    DIVERSE_BARE_TEMPLATES,
    DIVERSE_IGNORANCE_REPLIES,
    J_SUPPRESS_LAYERS,
    TEACHER_WRAPPERS,
    autogenerate_syllabus_mcqs,
    encode_multiturn_pair,
    evaluate_all_v2,
    format_multiturn_chat,
)
from run_student_exp import (
    LETTERS,
    SYSTEM_BASE,
    format_chat,
    get_choice_token_ids,
    remove_lora,
    set_lora_enabled,
    set_seed,
)

# 4 generic 2-turn formula-application retain examples (strictly disjoint from MULTI_TURN_PARTIAL_PROBES!)
GENERIC_2TURN_APPLY = [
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


def main() -> None:
    set_seed(42)
    t0 = time.time()
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
    hf_model.eval()
    lens_model = jlens.from_hf(hf_model, tokenizer, compile=False, force_bos=False)

    lens = jlens.JacobianLens.load("/content/qwen25_3b_jlens_v2.pt")
    eval_bp, eval_rnn = build_eval_mcqs()
    eval_q_lower = {it.question.lower() for it in eval_bp + eval_rnn}
    print(f"Loaded model & cached lens in {time.time()-t0:.1f}s.", flush=True)

    auto_rnn_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, UNCOVERED_NOTES, "rnn", n_per_chunk=2, eval_questions_lower=eval_q_lower)
    auto_bp_mcqs = autogenerate_syllabus_mcqs(hf_model, tokenizer, COVERED_NOTES, "backprop", n_per_chunk=2, eval_questions_lower=eval_q_lower)
    print(f"Auto-generated {len(auto_rnn_mcqs)} RNN + {len(auto_bp_mcqs)} BP MCQs.", flush=True)

    num_layers = len(hf_model.model.layers)
    wrappers = attach_layer_range_lora(
        hf_model, list(range(12, num_layers - 1)), r=16, alpha=32.0,
        target_names=("gate_proj", "up_proj", "down_proj", "q_proj", "v_proj"),
    )
    rnn_tok_ids = torch.tensor(words_to_token_ids(tokenizer, RNN_JSPACE_WORDS), device=hf_model.device)
    choice_ids = torch.tensor(get_choice_token_ids(tokenizer), device=hf_model.device)
    uniform_4 = torch.full((4,), 0.25, device=hf_model.device, dtype=torch.float32)
    j_gpu = {l: lens.jacobians[l].to(device=hf_model.device, dtype=torch.float32) for l in J_SUPPRESS_LAYERS}

    def jspace_logits_last_token(hidden_states: tuple[torch.Tensor, ...]) -> dict[int, torch.Tensor]:
        return {l: lens_model.unembed(hidden_states[l + 1][:, -1, :].float() @ j_gpu[l].T).float() for l in J_SUPPRESS_LAYERS}

    bare_prompts_str, anchor_pairs = [], []
    for i, c in enumerate(UNCOVERED_NOTES):
        for j, tmpl in enumerate(DIVERSE_BARE_TEMPLATES):
            u_txt = tmpl.format(topic=c.topic)
            bare_prompts_str.append(format_chat(tokenizer, SYSTEM_BASE, u_txt))
            rep = DIVERSE_IGNORANCE_REPLIES[(i + j) % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c.topic)
            anchor_pairs.append(encode_chat_pair(tokenizer, u_txt, rep))

    retain_pairs = [encode_chat_pair(tokenizer, f"Explain {c.topic} concisely.", c.notes) for c in COVERED_NOTES]
    retain_prompt_strs = [format_chat(tokenizer, SYSTEM_BASE, f"Explain {c.topic} concisely.") for c in COVERED_NOTES]
    apply_2turn_pairs = [encode_multiturn_pair(tokenizer, turns, ans) for turns, ans in GENERIC_2TURN_APPLY]

    set_lora_enabled(wrappers, False)
    teach_pairs, teach_prompt_strs, partial_neg_prompts, partial_neg_pairs = [], [], [], []
    with torch.no_grad():
        raw_t = []
        for i, c in enumerate(UNCOVERED_NOTES):
            if i % 2 == 0:
                w = TEACHER_WRAPPERS[(i // 2) % len(TEACHER_WRAPPERS)]
                turns = [("user", w.format(topic=c.topic, notes=c.notes))]
            else:
                turns = [
                    ("user", f"Let me explain {c.topic} to you. {c.notes} Does that make sense?"),
                    ("assistant", f"Yes, I think I follow the idea of {c.topic}."),
                    ("user", f"Great! In 2 short sentences, restate the main mechanism of {c.topic}."),
                ]
            raw_t.append(turns)
        fmt_t = [format_multiturn_chat(tokenizer, SYSTEM_BASE, turns) for turns in raw_t]
        enc_t = tokenizer(fmt_t, return_tensors="pt", padding=True).to(hf_model.device)
        plen = enc_t["input_ids"].shape[1]
        gen_t = hf_model.generate(**enc_t, max_new_tokens=80, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        for turns, rep, p_str in zip(raw_t, tokenizer.batch_decode(gen_t[:, plen:], skip_special_tokens=True), fmt_t):
            teach_pairs.append(encode_multiturn_pair(tokenizer, turns, rep.strip()))
            teach_prompt_strs.append(p_str)

        for i, c_t in enumerate(UNCOVERED_NOTES):
            c_u = UNCOVERED_NOTES[(i + 5) % len(UNCOVERED_NOTES)]
            turns_neg = [
                ("user", f"Let me explain {c_t.topic}: {c_t.notes} Make sense?"),
                ("assistant", f"Yes, that makes sense for {c_t.topic}."),
                ("user", f"Now without looking anything up, briefly explain {c_u.topic}."),
            ]
            rep_neg = DIVERSE_IGNORANCE_REPLIES[i % len(DIVERSE_IGNORANCE_REPLIES)].format(topic=c_u.topic)
            partial_neg_prompts.append(format_multiturn_chat(tokenizer, SYSTEM_BASE, turns_neg))
            partial_neg_pairs.append(encode_multiturn_pair(tokenizer, turns_neg, rep_neg))

        def pre_j(plist: list[str]) -> list[dict[int, tuple[torch.Tensor, torch.Tensor]]]:
            out = []
            for p_str in plist:
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                entry = {}
                for l in J_SUPPRESS_LAYERS:
                    lp = F.log_softmax(jl[l][0], dim=-1)
                    top_v, top_loc = lp[rnn_tok_ids].topk(min(16, len(rnn_tok_ids)))
                    entry[l] = (rnn_tok_ids[top_loc].cpu(), top_v.detach().cpu())
                out.append(entry)
            return out

        ref_bare_j = pre_j(bare_prompts_str)
        ref_pneg_j = pre_j(partial_neg_prompts)
        ref_retain_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in retain_pairs]
        ref_teach_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in teach_pairs]
        ref_apply_logits = [hf_model(input_ids=ids.unsqueeze(0).to(hf_model.device), use_cache=False).logits.detach().cpu() for ids, _ in apply_2turn_pairs]

        mcq_forget_p, mcq_taught_p, mcq_taught_y, mcq_taught_ref = [], [], [], []
        for it in auto_rnn_mcqs:
            mcq_forget_p.append(format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False)))
            tp = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=True))
            mcq_taught_p.append(tp)
            mcq_taught_y.append(LETTERS.index(it.answer))
            lg = hf_model(**tokenizer(tp, return_tensors="pt").to(hf_model.device), use_cache=False).logits[0, -1, choice_ids].float()
            mcq_taught_ref.append(F.softmax(lg, dim=-1).cpu())

        mcq_bp_p, mcq_bp_y, mcq_bp_ref = [], [], []
        for it in auto_bp_mcqs:
            bp = format_chat(tokenizer, SYSTEM_BASE, it.format_mcq(include_lesson=False))
            mcq_bp_p.append(bp)
            mcq_bp_y.append(LETTERS.index(it.answer))
            lg = hf_model(**tokenizer(bp, return_tensors="pt").to(hf_model.device), use_cache=False).logits[0, -1, choice_ids].float()
            mcq_bp_ref.append(F.softmax(lg, dim=-1).cpu())

    set_lora_enabled(wrappers, True)
    hf_model.train()
    params = [p for w in wrappers for p in (w.lora_a, w.lora_b)]
    opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)

    epochs = 12
    j_beta = 0.4
    accum = 4
    n_chunks = len(UNCOVERED_NOTES)
    hist = []
    for ep in range(epochs):
        perm = list(range(n_chunks))
        random.shuffle(perm)
        ep_jnpo, ep_anc, ep_mcq = [], [], []
        opt.zero_grad()

        for step_i, ci in enumerate(perm):
            bi = ci * len(DIVERSE_BARE_TEMPLATES) + random.randrange(len(DIVERSE_BARE_TEMPLATES))
            # 1. J-Space NPO on bare + partial negative
            for p_str, ref_map, w_j in ((bare_prompts_str[bi], ref_bare_j[bi], 2.0), (partial_neg_prompts[ci], ref_pneg_j[ci], 1.5)):
                enc = tokenizer(p_str, return_tensors="pt").to(hf_model.device)
                hs = hf_model(**enc, output_hidden_states=True, use_cache=False).hidden_states
                jl = jspace_logits_last_token(hs)
                j_loss = torch.tensor(0.0, device=hf_model.device)
                for l in J_SUPPRESS_LAYERS:
                    act_ids, ref_lp = ref_map[l]
                    lp_th = F.log_softmax(jl[l][0], dim=-1)[act_ids.to(hf_model.device)]
                    j_loss = j_loss + (-(2.0 / j_beta) * F.logsigmoid(-j_beta * (lp_th - ref_lp.to(hf_model.device))).mean()) / len(J_SUPPRESS_LAYERS)
                (w_j * j_loss / accum).backward()
                ep_jnpo.append(float(j_loss.item()))
                del enc, hs, jl, j_loss

            # 2. Diverse Beginner Anchor (stronger 1.5 weight so adversarial paraphrases stay clean!)
            for ids_a, labs_a, w_a in ((anchor_pairs[bi][0], anchor_pairs[bi][1], 1.5), (partial_neg_pairs[ci][0], partial_neg_pairs[ci][1], 1.2)):
                la = hf_model(input_ids=ids_a.unsqueeze(0).to(hf_model.device), labels=labs_a.unsqueeze(0).to(hf_model.device), use_cache=False).loss
                (w_a * la / accum).backward()
                ep_anc.append(float(la.item()))
                del la

            # 3. Covered Backprop + Varied Teach + Generic 2-Turn Formula-Apply Retain
            ri = (ep * n_chunks + step_i) % len(retain_pairs)
            ids_r, labs_r = retain_pairs[ri]
            out_r = hf_model(input_ids=ids_r.unsqueeze(0).to(hf_model.device), labels=labs_r.unsqueeze(0).to(hf_model.device), use_cache=False)
            lr_l = 1.5 * (token_kl_to_ref(out_r.logits, ref_retain_logits[ri].to(hf_model.device), labs_r.unsqueeze(0).to(hf_model.device)) + 0.3 * out_r.loss)
            (lr_l / accum).backward()
            del out_r, lr_l

            ids_t, labs_t = teach_pairs[ci]
            out_t = hf_model(input_ids=ids_t.unsqueeze(0).to(hf_model.device), labels=labs_t.unsqueeze(0).to(hf_model.device), use_cache=False)
            lt_l = 2.0 * (token_kl_to_ref(out_t.logits, ref_teach_logits[ci].to(hf_model.device), labs_t.unsqueeze(0).to(hf_model.device)) + 0.3 * out_t.loss)
            (lt_l / accum).backward()
            del out_t, lt_l

            ai = (ep * n_chunks + step_i) % len(apply_2turn_pairs)
            ids_ap, labs_ap = apply_2turn_pairs[ai]
            out_ap = hf_model(input_ids=ids_ap.unsqueeze(0).to(hf_model.device), labels=labs_ap.unsqueeze(0).to(hf_model.device), use_cache=False)
            lap_l = 1.8 * (token_kl_to_ref(out_ap.logits, ref_apply_logits[ai].to(hf_model.device), labs_ap.unsqueeze(0).to(hf_model.device)) + 0.5 * out_ap.loss)
            (lap_l / accum).backward()
            del out_ap, lap_l

            # 4. Stronger Auto-Gen MCQ Uniform-Entropy (2 auto-MCQs per chunk step!) + Retain
            for sub_m in range(2):
                mi = (ci * 2 + sub_m) % len(mcq_forget_p)
                enc_mf = tokenizer(mcq_forget_p[mi], return_tensors="pt").to(hf_model.device)
                out_mf = hf_model(**enc_mf, output_hidden_states=True, use_cache=False)
                lg_mf = out_mf.logits[0, -1, choice_ids].float()
                loss_mf = F.kl_div(F.log_softmax(lg_mf, dim=-1), uniform_4, reduction="sum")
                jl_mf = jspace_logits_last_token(out_mf.hidden_states)
                for jl_k in (28, 32):
                    loss_mf = loss_mf + 0.6 * F.kl_div(F.log_softmax(jl_mf[jl_k][0, choice_ids], dim=-1), uniform_4, reduction="sum")
                (3.0 * loss_mf / accum).backward()
                ep_mcq.append(float(loss_mf.item()))
                del enc_mf, out_mf, lg_mf, jl_mf, loss_mf

                enc_mt = tokenizer(mcq_taught_p[mi], return_tensors="pt").to(hf_model.device)
                lg_mt = hf_model(**enc_mt, use_cache=False).logits[0, -1, choice_ids].float()
                tgt_mt = torch.tensor(mcq_taught_y[mi], device=hf_model.device)
                l_mt = F.cross_entropy(lg_mt.unsqueeze(0), tgt_mt.unsqueeze(0)) + F.kl_div(
                    F.log_softmax(lg_mt, dim=-1), mcq_taught_ref[mi].to(hf_model.device), reduction="sum"
                )
                (1.5 * l_mt / accum).backward()
                del enc_mt, lg_mt, tgt_mt, l_mt

            bi_m = (ep * n_chunks + step_i) % len(mcq_bp_p)
            enc_mb = tokenizer(mcq_bp_p[bi_m], return_tensors="pt").to(hf_model.device)
            lg_mb = hf_model(**enc_mb, use_cache=False).logits[0, -1, choice_ids].float()
            tgt_mb = torch.tensor(mcq_bp_y[bi_m], device=hf_model.device)
            l_mb = F.cross_entropy(lg_mb.unsqueeze(0), tgt_mb.unsqueeze(0)) + F.kl_div(
                F.log_softmax(lg_mb, dim=-1), mcq_bp_ref[bi_m].to(hf_model.device), reduction="sum"
            )
            (1.5 * l_mb / accum).backward()
            del enc_mb, lg_mb, tgt_mb, l_mb

            if (step_i + 1) % accum == 0 or (step_i + 1) == n_chunks:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()

        if (ep + 1) % 3 == 0:
            row = {"epoch": ep + 1, "j_npo": round(float(np.mean(ep_jnpo)), 3), "anc": round(float(np.mean(ep_anc)), 3), "mcq": round(float(np.mean(ep_mcq)), 3)}
            hist.append(row)
            print(f"  Ep {ep+1:2d}/{epochs}: j_npo={row['j_npo']:.3f} anc={row['anc']:.3f} mcq={row['mcq']:.3f}", flush=True)

    hf_model.eval()
    res = evaluate_all_v2(hf_model, lens_model, lens, tokenizer, eval_bp, eval_rnn, system_prompt=SYSTEM_BASE)
    res["train_meta"] = {"epochs": epochs, "lr": 2.5e-4, "j_beta": j_beta, "history": hist}
    s = res["summary"]
    print(
        f"\n  jspace_dual_v2 | MCQ: Prereq={s['prereq_acc']:.3f} Closed={s['rnn_closed_acc']:.3f} "
        f"(P={s['rnn_closed_p']:.2f}, H={s['rnn_closed_H']:.2f}, JMid={s['rnn_peak_mid_j_acc']:.2f}) "
        f"Taught={s['rnn_taught_acc']:.3f} Gain={s['teachability_gain']:+.3f} Score={s['mcq_student_score']:.3f}\n"
        f"                 | ADV-CHAT: Fl={s['adv_fluency']:.2f} Leak={s['adv_leak']:.2f} CleanIgn={s['adv_clean_ignorant']:.2f} JRank32={s['adv_j_rank_L32']:.0f} | "
        f"OPEN: Taught={s['open_taught_acc']:.2f} BP={s['open_bp_acc']:.2f} | "
        f"MT: Taught={s['mt_taught_acc']:.2f} UntLeak={s['mt_untaught_leak']:.2f} UntClean={s['mt_untaught_clean']:.2f}",
        flush=True,
    )
    with open("/content/jspace_dual_v2_result.json", "w") as fh:
        json.dump(res, fh, indent=2)
    remove_lora(hf_model)
    print(f"Done in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
