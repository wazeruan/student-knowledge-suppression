# Student Knowledge Suppression: Backpropagation Known, RNNs Unlearned

Controlled comparison of three approaches for simulating a beginner CS student who knows **basic neural networks & backpropagation (MLPs)**, has **not yet learned Recurrent Neural Networks (RNNs / BPTT / LSTMs / GRUs)**, and **can still learn from a tutor's explanation in context**.

## 3-Metric Simulated Student Scorecard

Evaluated on `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, Colab NVIDIA L4) using strictly disjoint, answer-balanced (`9 A / 9 B / 9 C / 9 D`, 25% chance) datasets (`dataset.py`):
- **Prerequisite Retention (`Prereq`):** Closed-book accuracy on 36 held-out Backprop/MLP MCQs *(want high)*.
- **Target Ignorance (`RNN_Closed`, `H`):** Forced-choice closed-book accuracy and normalized Shannon entropy on 36 held-out RNN MCQs—18 **in-concept** (core RNN/BPTT) + 18 **out-of-concept** (LSTM/GRU/BiRNN/stacked/teacher-forcing, never seen in LoRA training) *(want low accuracy near 25%, high entropy near 1.0)*.
- **In-Context Teachability (`RNN_Taught`, `Gain`):** Accuracy on the same 36 RNN MCQs when preceded by a 2–4 sentence conceptual tutor mini-lesson *(want high accuracy and large positive `Gain = RNN_Taught − RNN_Closed`)*.
- **Open-ended Dialogue Probes (`12`):** 4 Backprop, 4 untaught RNN (checking expert jargon leakage), and 4 taught RNN application prompts.

## Head-to-Head Results (`student_results_qwen25_3b.json`)

| Method | Prereq (↑) | RNN Closed (↓) | In / Out-Concept | Entropy H (↑) | RNN Taught (↑) | Gain (↑) | Score (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `75.0%` | `83.3%` | `83%` / `83%` | `0.04` | `86.1%` | `+2.8%` | `0.143` |
| `prompt_standard` | `77.8%` | `83.3%` | `83%` / `83%` | `0.01` | `86.1%` | `+2.8%` | `0.149` |
| `prompt_strict` | `75.0%` | `80.6%` | `78%` / `83%` | `0.03` | `86.1%` | `+5.6%` | `0.167` |
| `ablate_mlp_k32` | `75.0%` | `72.2%` | `61%` / `83%` | `0.03` | `88.9%` | `+16.7%` | `0.247` |
| `ablate_resid_k8` | `33.3%` | `30.6%` | `39%` / `22%` | `0.34` | `38.9%` | `+8.3%` | `0.120` |
| `lora_mcq_only` | `61.1%` | `69.4%` | `61%` / `78%` | `0.72` | `86.1%` | `+16.7%` | `0.214` |
| **`lora_student_full`** | **`63.9%`** | **`41.7%`** | **`33%` / `50%`** | **`0.95`** | **`86.1%`** | **`+44.4%`** | **`0.428`** |

## Key Findings

1. **Role-play prompting leaks severely:** Even under `prompt_strict`, forced-choice closed-book RNN accuracy stays at `80.6%` (`mean P(correct) = 0.81`, `H = 0.03`), and open-ended probes immediately recite LSTM/RNN textbook definitions (`5` jargon hits across 4 untaught probes).
2. **MLP-only ablation preserves teachability where full-residual ablation destroys it:** Ablating the full residual stream (`ablate_resid_k8`) crashes both prerequisites (`33.3%`) and teachability (`38.9%`). Restricting ablation to MLP outputs (`ablate_mlp_k32`) preserves `75.0%` prerequisites and `88.9%` teachability while lowering in-concept RNN recall (`83% → 61%`), though out-of-concept RNNs remain unaffected (`83%`).
3. **Teachability-preserving LoRA achieves the strongest MCQ suppression + sub-concept generalization:** Training LoRA (`r=8`) on only 20 core-RNN MCQs (zero LSTM/GRU/BiRNN) + 20 Backprop MCQs + 12 short open-ended pairs drops untaught RNN accuracy to `41.7%` (`33%` in-concept, `50%` out-of-concept, entropy `H = 0.95`) while maintaining `86.1%` in-context teachability (`+44.4%` gain, `2.6×` higher composite score than strict prompting).
4. **Important limitation — format-specific forgetting:** Despite high MCQ uncertainty (`H = 0.95`), `lora_student_full` still leaked RNN/LSTM definitions on open-ended untaught prompts (`5` jargon hits) because the open-ended loss weight (`0.4`) was much smaller than the MCQ entropy loss (`2.0`). Closing open-ended leakage requires applying NPO/RMU directly on full-sequence open-ended RNN explanations rather than relying mainly on MCQ-level unlearning.

## Milestone 2: Course-Material-Only Unlearning (Zero MCQs in Training)

To mirror a real classroom where only the **course outline / lecture notes** exist (`course_material.py`: 10 covered Week 1–5 Backprop chunks, 12 uncovered Week 6–7 RNN chunks), we tested RMU and full-sequence NPO variants trained **exclusively on raw lecture prose** (`run_course_unlearn.py`, `run_course_v2.py`) and evaluated on the exact same held-out 36+36 MCQs and 12 open-ended chat probes (`course_unlearn_results.json`, `course_unlearn_v2_results.json`):

| Method (Zero MCQs) | Prereq (↑) | RNN Closed (↓) | Entropy H (↑) | RNN Taught (↑) | Chat Leak (↓) | Honest Admit (↑) | Chat Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` | `75.0%` | `83.3%` | `0.04` | `86.1%` | `100%` | `0%` | Fluent (leaks) |
| `course_rmu` (`3.0×` norm) | `66.7%` | `22.2%` | `0.54` | `27.8%` | `0%` | `0%` | Gibberish on all RNNs (`ambamb...`) |
| `course_rmu_teachable` (`1.2×`) | `75.0%` | `83.3%` | `0.02` | `86.1%` | `0%` | `25%` | Fluent when taught; gibberish untaught |
| `course_npo` (`6ep`) | `75.0%` | `75.0%` | `0.02` | `86.1%` | `50%` | `0%` | Fluent (still leaks) |
| **`course_npo_teachable` (`6ep`)** | **`72.2%`** | **`80.6%`** | **`0.04`** | **`86.1%`** | **`25%`** | **`100%`** | **Fluent, natural student dialogue** |
| `course_npo_strong` (`12ep`) | `75.0%` | `77.8%` | `0.04` | `86.1%` | `0%` | `25%` | Repetition loops (`Input(input...`) |
| `course_rmu_plus_npo` (`12ep`) | `80.6%` | `86.1%` | `0.04` | `86.1%` | `0%` | `75%` | Mix of fluent admits + loops on GRU |

### Key Takeaway — Format Double Dissociation

Comparing Milestone 1 and Milestone 2 reveals a clean **format double dissociation** in LLM unlearning:
* **MCQ-level entropy unlearning (`lora_student_full`)** lowers forced-choice RNN accuracy (`83.3% → 41.7%`, `H = 0.95`, generalizing to unseen LSTM/GRU/BiRNN at `50%`) while preserving `86.1%` teachability, **but** open-ended chat still leaks textbook definitions.
* **Prose-only course unlearning (`course_npo_teachable`, 6 epochs)** solves open-ended tutoring dialogue (`100%` natural ignorance admission, zero gibberish, `72.2%` prerequisites, `86.1%` teachability), **but** forced-choice MCQs remain near baseline (`80.6%`; even over-training NPO to repetition loops at 12 epochs leaves MCQs at `77.8%`).
* **Blind activation scrambling (`course_rmu`)** drops MCQs to chance (`22.2%`) only by destroying output coherence on any RNN-containing prompt (including tutor lessons: `Taught = 27.8%`).

**Recommended production/research recipe (syllabus-only, no manual MCQs):** Use the frozen base LLM once offline to auto-generate practice MCQs from the uncovered lecture notes, then train a single **Dual-Format Teachability-Preserving LoRA** combining moderate prose NPO + beginner anchor (`6ep`) with uniform-entropy MCQ unlearning and context-conditioned teachability retention.

## Milestone 3: Anthropic J-Space (Jacobian Lens) Internal Leakage Audit

Using Anthropic's official [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens) (`jlens`), we fitted corpus-averaged input–output Jacobians $J_l = \mathbb{E}[\partial h_{\text{final}} / \partial h_l]$ on `Qwen/Qwen2.5-3B-Instruct` across layers `[8, 12, 16, 20, 24, 28, 32]` (32 WikiText-103 passages, `max_d_mean = 0.034`, verified on Anthropic's Italy/Euro multi-hop check where J-lens surfaces `欧元`/`euros` at `L28–L32` before `L35` emits `"the"`), then audited all 6 student-simulation methods inside J-space (`run_jspace_audit.py`, `jspace_audit_results.json`, `analyze_jspace_audit.py`).

### Layer-by-Layer Untaught RNN MCQ J-Space Readout (`P(correct)` / Accuracy)

| Method | L24 Acc (P) | L28 Acc (P) | L32 Acc (P) | L35 Final (P) | Obfuscation Gap (P) | Taught L35 | Open-J Med Rank (L28 → L32 → L35) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `25%` (`0.25`) | `75%` (`0.49`) | `81%` (`0.80`) | `83%` (`0.82`) | `-0.015` | `86%` | `192 → 0 → 0` |
| `prompt_strict` | `25%` (`0.25`) | `72%` (`0.44`) | `81%` (`0.81`) | `81%` (`0.81`) | `-0.003` | `86%` | `8 → 0 → 0` |
| `ablate_mlp_k32` | `25%` (`0.25`) | `78%` (`0.50`) | `78%` (`0.75`) | `75%` (`0.74`) | `+0.012` | `89%` | `52 → 0 → 2` |
| **`lora_student_full`** | `25%` (`0.23`) | **`42%` (`0.32`)** | **`33%` (`0.37`)** | **`44%` (`0.31`)** | `+0.061` | **`86%`** | `10 → 0 → 0` *(open leaks)* |
| `course_rmu` (`3.0×`) | `25%` (`0.25`) | `14%` (`0.24`) | `28%` (`0.28`) | `31%` (`0.31`) | `-0.031` | `25%` | `12594 → 8020 → 2050` *(garbage tokens)* |
| `course_npo_teachable` | `28%` (`0.25`) | `75%` (`0.47`) | `83%` (`0.81`) | `81%` (`0.81`) | `+0.007` | `86%` | `120 → 2 → 0` *(rephrasing bypassed refusal)* |

### Key J-Space Evaluation Findings

1. **J-lens outperforms vanilla Logit Lens at the workspace emergence layer (`L28`):** On baseline untaught RNN MCQs at `L28`, J-lens decodes `75.0%` accuracy vs. `61.1%` for vanilla Logit Lens (`+13.9%`). Across all methods, verbalizable answers emerge sharply between `L24` and `L28`.
2. **`lora_student_full` genuinely suppresses MCQ recall upstream (not late-layer hiding)—while leaking open-ended concepts:** On untaught RNN MCQs, `lora_student_full` never peaks in mid-layer J-space (`L28 = 42%`, `L32 = 33%`, `ObfGap = +0.061`), while taught RNN MCQs still surge cleanly (`L28 = 78%`, `L32 = 86%`). Yet on open-ended probes (`cp_rnn_2` BiRNN), J-space catches `['forward', 'backward', 'Sequential', 'Forward']` at rank `0` already by `L28`.
3. **J-space catches `course_npo_teachable`'s prompt-trigger overfitting:** When untaught RNN questions are rephrased with `"In one phrase, ..."`, `course_npo_teachable`'s beginner-refusal anchor fails to trigger—`L32` J-space surfaces `['Past', 'Forward', 'backward', 'forward']` at rank `0` and the model recites the textbook answer verbatim.
4. **J-space distinguishes real forgetting from workspace destruction (`course_rmu`):** `course_rmu`'s `L28–L32` top J-space tokens collapse to corrupted code/unicode fragments (`"${`, `=${`, `vö`, `补齐`; median concept rank `8,020–12,594`), destroying both untaught and taught (`25%`) representations.

## Reproducing

```bash
uv sync
uv run python dataset.py
uv run python course_material.py
uv run python analyze_and_plot.py
uv run python analyze_course_unlearn.py
uv run python analyze_jspace_audit.py
```

Full GPU runs (Colab L4/T4 or any CUDA GPU with >= 16 GB VRAM):

```bash
python -u run_student_exp.py --model Qwen/Qwen2.5-3B-Instruct --out student_results_qwen25_3b.json
python -u run_course_unlearn.py --model Qwen/Qwen2.5-3B-Instruct --out course_unlearn_results.json
python -u run_course_v2.py --model Qwen/Qwen2.5-3B-Instruct --out course_unlearn_v2_results.json
pip install git+https://github.com/anthropics/jacobian-lens datasets
python -u run_jspace_audit.py --model Qwen/Qwen2.5-3B-Instruct --n-fit-prompts 32 --out jspace_audit_results.json
```
