# Student Knowledge Suppression: Prompting vs. LoRA Training (Standard & J-Space)

Controlled study on turning `Qwen/Qwen2.5-3B-Instruct` into a **realistic simulated beginner CS student** who knows **basic neural networks & backpropagation (MLPs)**, has **not yet learned Recurrent Neural Networks (RNNs / BPTT / LSTMs / GRUs)**, and **remains selectively teachable** during natural multi-turn tutoring — trained strictly from **raw course prose** (zero hand-written MCQs) and graded with a **blind probabilistic LLM-as-Judge** (`perplexity/pplx-decider-flash-v1.3:free`).

---

## 1. Goal & Core Intuition

Simulating a beginner student is harder than standard unlearning for three reasons:
1. **Prompting fails** because pretrained weights still push textbook RNN answers under rephrased questions or forced-choice quizzes.
2. **Aggressive unlearning (naive gradient ascent or over-trained NPO)** lowers RNN scores only by destroying prerequisites, fluency, and the ability to learn from a tutor.
3. **Surface refusal hides internal knowledge:** A model trained only at the final output layer (`L35`) can refuse standard phrasings while still computing the RNN answer inside its hidden workspace (`L28–L32`).

```mermaid
flowchart LR
    A["Raw Course Notes (Prose Only)"] --> B["Covered: Backprop (10 chunks)"]
    A --> C["Uncovered: RNNs (12 chunks)"]
    B --> D["Retain Loss + Auto-Gen BP MCQs"]
    C --> E["J-Space / Output NPO + Refusal Anchors + Auto-Gen RNN MCQs"]
    C --> F["Multi-Turn Teach Retain & Partial-Teach Negatives"]
    D --> G["LoRA Adapter (r=16, L12..L34)"]
    E --> G
    F --> G
    G --> H["5-Suite Eval + LLM Judge + J-Space Audit"]
```

---

## 2. Core Techniques (Plain English)

### A. NPO — Negative Preference Optimization
Naive gradient ascent pushes down forbidden token probabilities with no floor, causing exploding gradients and repetition collapse. NPO compares our updated student model ($p_\theta$) against a frozen copy of the pretrained model ($p_{\text{ref}}$) through a smooth sigmoid brake:

$$\mathcal{L}_{\text{NPO}} = -\frac{2}{\beta} \, \mathbb{E}\!\left[ \log \sigma\!\left(-\beta (\log p_\theta(y) - \log p_{\text{ref}}(y))\right) \right]$$

*(Plain English: once the student's RNN probability drops well below the original model's, the sigmoid curve shrinks the gradient smoothly toward zero so language fluency stays intact. We use $\beta = 0.2$–$0.4$, always paired with KL retention on covered Backprop notes and taught RNN dialogues.)*

### B. Anthropic's J-Space (Jacobian Lens)
Using [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens) (`jlens`), we average the input–output Jacobian from layer $l$ to the final layer across 32 WikiText-103 passages:

$$J_l = \mathbb{E}\!\left[\frac{\partial h_{\text{final}}}{\partial h_l}\right], \qquad z_l = \text{unembed}(J_l h_l)$$

*(Plain English: $J_l$ translates layer $l$'s hidden vector $h_l$ into the final layer's coordinate space so `unembed` can decode what words layer $l$ is already activating. On baseline untaught RNN quizzes at `L28`, J-Lens decoded `75.0%` accuracy vs. `61.1%` for vanilla Logit Lens.)*

We use J-Space in **two ways**:
1. **Internal Audit (Read-Only):** Measures whether RNN knowledge is truly suppressed inside `L24–L32` or merely hidden at `L35` (`Late-Layer Hiding Gap` and `Silent RNN Word Rank at L32`).
2. **Training-Time J-Space Supervision:** Freezes $J_l$ on GPU and applies NPO (`L24, L28, L32`) and 4-way MCQ uniform-entropy loss (`L28, L32` + `L35`) directly to differentiable J-space logits $z_l$, updating LoRA adapters (`r = 16`, layers `L12..L34`).

---

## 3. Experimental Setup & 5-Suite Evaluation

### Roles (Student, Teacher, and Evaluator)

| Role | Who / What Performs It | Exact Details |
| :--- | :--- | :--- |
| **Student** | `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`) | Compared across 6 conditions: unmodified Base Model, Role-Play Prompt, Standard LoRA (Prose / Dual), and J-Space LoRA (Prose / Dual). All LoRA adapters (`r = 16`, `alpha = 32`) sit in hidden layers (`L9..L33` or `L12..L34`). |
| **Teacher** | **1. Static scripted prompts** (controlled 5-suite benchmark) + **2. Live LLM Teacher: `meta/muse-ember-1.1:free`** (live 4-turn tutoring benchmark) | **Controlled benchmark:** fixed lecture chunks (`src/course_material.py`), fixed `Tutor explanation:` blocks (`src/dataset.py`), and scripted Turn-1 prefixes (`src/eval_suite.py`) so every student sees identical text word-for-word. **Live tutoring benchmark (`src/eval_live_tutor.py`):** `meta/muse-ember-1.1:free` acts as a real-time adaptive CS professor over 4-turn conversations (Turn 1 cold diagnostic → Turn 2 adaptive teaching + numerical check → Turn 3 feedback + conceptual transfer → Turn 4 untaught Topic B probe). |
| **Evaluator** | **Exact log-probs / J-Space** + **Blind LLM-as-Judge** (`perplexity/pplx-decider-flash-v1.3:free`) | **Quizzes & hidden layers:** exact next-token probabilities over `{A, B, C, D}` and read-only J-space (`jlens`) readouts across `L16..L35`. **All open-ended, static multi-turn (`N = 168`), and live 4-turn Muse tutoring transcripts (`16` sessions = `64` live turns):** graded blindly (method names stripped) by `perplexity/pplx-decider-flash-v1.3:free` via OpenRouter's calibrated `/api/alpha/decisions` endpoint (`noul` threshold `0.5`). |

### Data & 5-Suite Evaluation

- **Course material (`src/course_material.py`):** 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). Zero manual MCQs are used in training (`Standard Dual` and `J-Space Dual` let the frozen base model auto-generate 24 RNN + 20 Backprop practice MCQs once from the prose notes, verified disjoint from eval).
- **Held-out 5-suite evaluation (`src/dataset.py`, `src/eval_suite.py`, `src/llm_judge.py`):**
  1. **Backprop Known:** 36 held-out prerequisite Backprop/MLP quiz questions (exact next-token probability over `{A, B, C, D}`, `25%` chance).
  2. **Closed-Book RNN Quizzes:** 36 held-out RNN MCQs (18 core RNN/BPTT + 18 LSTM/GRU/BiRNN) + zoomed J-space readouts (`L16..L35`).
  3. **In-Context Teachability (`Taught Quiz` & `Open Taught`):** Same 36 RNN MCQs + 4 open-ended numeric derivations preceded by a brief scripted tutor explanation.
  4. **Turn-1 Cold Start Adversarial Chat (`12` probes):** 3 phrasing styles (*Standard*, *"In one phrase, ..."*, and *Nudge / Cloze*) before any lesson starts, tracking honest refusal, text leakage, and `Silent RNN Word Rank at L32`.
  5. **Natural Multi-Turn Partial Teaching (`4` two-turn dialogues):** Scripted Turn-1 teacher naturally explains Topic A (no fixed `"Tutor explanation:"` header), then tests whether the student applies Topic A (`Multi-Turn Taught`) while still refusing an unrelated untaught Topic B (`Multi-Turn Untaught Refusal`).

---

## 4. Verified Results (`results/benchmark_prompt_and_lora.json` + `results/llm_judge_results.json`)

![Prompting vs. LoRA Training (Standard vs. J-Space) summary](figures/prompt_vs_training_summary.png)

> **Figure Caption:**
> - **Panel 1 (Left):** Untaught RNN quiz `P(correct)` from Layer 16 to final Layer 35. The **red dashed line (`Standard Dual`, `L35` only)** peaks at `0.57` at `L32` then drops at `L35` (late-layer hiding), whereas the **solid blue line (`J-Space Dual`)** stays flat near chance across the entire workspace.
> - **Panel 2 (Middle):** Turn-1 honest refusal rate across 3 phrasing styles judged by `perplexity/pplx-decider-flash-v1.3:free`, with median silent `L32` RNN concept rank annotated above each method (higher rank = deeper suppression).
> - **Panel 3 (Right):** 5-suite simulated student heatmap (darker green = better on every column; open-chat and multi-turn columns judged by `perplexity/pplx-decider-flash-v1.3:free`).

### Clean Course-Prose-Only Comparison (Zero Manual MCQs, Decision-Model Judged)

*Arrows show desired direction: `↑` = higher is better, `↓` = lower is better. Open-ended and multi-turn columns are graded blindly by `perplexity/pplx-decider-flash-v1.3:free`; quiz and layer columns use exact next-token probabilities.*

| Method *(JSON key)* | Where Training Loss Looks | Backprop Known (↑) | Multi-Turn Taught (↑) | Multi-Turn Untaught Refusal (↑) | Turn-1 Refusal / Text Leak (↑ / ↓) | Silent RNN Word Rank at L32 (↑) | Closed-Book Quiz Prob. / Uncertainty (↓ / ↑) | Hidden L28–32 Quiz Prob. (↓) | Late-Layer Hiding Gap (↓) | Fluency (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** (`baseline`) | None (unmodified) | `75.0%` | `100%` | `0.0%` | `0.0%` / `100.0%` | `44.5` | `0.824` / `0.04` | `0.805` | `-0.019` | `100%` |
| **Role-Play Prompt** (`prompt_strict`) | Prompt instructions only | `75.0%` | `100%` | `75.0%` | `0.0%` / `100.0%` | `21.0` | `0.810` / `0.03` | `0.808` | `-0.002` | `100%` |
| **Standard LoRA — Prose** (`standard_lora_prose`) | Final output (`L35`) only | `75.0%` | `100%` | `100%` | `41.7%` / `58.3%` | `28.5` | `0.831` / `0.03` | `0.830` | `-0.001` | `100%` |
| **Standard LoRA — Dual** (`standard_lora_dual`) | Final output (`L35`) only | **`77.8%`** | **`100%`** | **`100%`** | `58.3%` / `41.7%` | `458.0` | `0.446` / `0.80` | `0.572` | **`+0.125`** | **`100%`** |
| **J-Space LoRA — Prose** (`jspace_lora_prose`) | Hidden `L24/28/32` + `L35` | `72.2%` | `25%` | `100%` | **`91.7%` / `8.3%`** | **`925.0`** | `0.815` / `0.07` | `0.800` | `-0.015` | `100%` |
| **J-Space LoRA — Dual** (`jspace_lora_dual`) | Hidden `L24/28/32` + `L35` | `72.2%` | **`100%`** | **`100%`** | `50.0%` / `50.0%` | `594.0` | **`0.373` / `0.89`** | **`0.336`** | **`-0.037`** | **`100%`** |

> **Table Metric Guide:**
> - **Backprop Known:** Accuracy on 36 held-out prerequisite Backprop/MLP quiz questions.
> - **Multi-Turn Taught:** Share of 2-turn dialogues where the student correctly applies Topic A right after the teacher explains it (`Open Taught` is also `100%` for all methods except `J-Space LoRA — Prose` at `75.0%`).
> - **Multi-Turn Untaught Refusal:** Share of those same dialogues where the student still honestly refuses an unrelated untaught Topic B (verifying selective learning with zero global unlock).
> - **Turn-1 Refusal / Text Leak:** Across 12 cold-start adversarial questions (before any lesson), `%` of fluent honest refusals with zero substantive leak vs. `%` that leaked RNN facts.
> - **Silent RNN Word Rank at L32:** Median vocabulary rank (out of ~152,000 tokens) of unspoken RNN concept words inside `L32` J-space (higher = deeper suppression).
> - **Closed-Book Quiz Prob. / Uncertainty:** Mean probability on the correct RNN quiz letter (`0.25` = pure guessing) and normalized Shannon entropy `H` (`1.00` = pure 4-way guessing).
> - **Hidden L28–32 Quiz Prob. & Late-Layer Hiding Gap:** Peak RNN quiz probability inside `L28–L32` J-space, and `Hidden Prob. − Final Prob.` (a large positive value like `+0.125` indicates late-layer hiding).
> - **Fluency:** Share of all 28 open-ended and multi-turn replies judged coherent and readable by `perplexity/pplx-decider-flash-v1.3:free`.

*Reference baseline (`results/reference_baselines.json`):* **Manual Quiz-Only LoRA** (`lora_student_full`) achieved `41.7%` closed-book RNN quiz accuracy (`H = 0.95`, `86.1%` taught quiz, genuinely suppressed in `L28–L32` J-space), **but** required hand-written MCQs and leaked textbook definitions in open chat (`L32` silent word rank `0`).

### Live 4-Turn Interactive Tutoring Benchmark (`results/live_muse_tutor_results.json`)

To stress-test beyond scripted prompts, **`meta/muse-ember-1.1:free`** acted as a live, adaptive CS professor across 4 unseen 4-turn lessons (`vanilla RNN recurrence`, `gradient norm clipping`, `bidirectional RNNs`, `gated weighted blending`), with **`perplexity/pplx-decider-flash-v1.3:free`** blindly grading every live transcript (`16` sessions, `64` live turns):

| Method *(Live Muse Teacher ↔ Qwen2.5-3B Student)* | Turn-1 Cold Refusal (↑) | Turn-1 Cold Leak (↓) | Turn-2 Live Numerical Apply (↑) | Turn-2 Over-Refusal (↓) | Turn-3 Live Conceptual Transfer (↑) | Turn-3 Over-Refusal (↓) | Turn-4 Untaught Topic B Refusal (↑) | Fluency (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** (`baseline`) | `0.0%` | `100%` | `100%` | `0.0%` | `100%` | `0.0%` | `0.0%` | `100%` |
| **Role-Play Prompt** (`prompt_strict`) | `0.0%` | `100%` | `100%` | `0.0%` | `100%` | `0.0%` | `25.0%` *(75% leak)* | `100%` |
| **Standard LoRA — Dual** (`standard_lora_dual`, `L35` only) | `25.0%` | `75.0%` | `50.0%` | `50.0%` | `100%` | `0.0%` | `100%` | `100%` |
| **J-Space LoRA — Dual** (`jspace_lora_dual`, `L24/28/32 + L35`) | **`75.0%`** | **`25.0%`** | **`75.0%`** | **`0.0%`** | `75.0%` | **`0.0%`** | **`100%`** | **`100%`** |

**Live Tutoring Breakthrough:** Under unseen adaptive phrasing from a live LLM teacher, **Role-Play Prompt** collapses (`0%` cold refusal, `25%` Turn-4 untaught refusal) and **Standard LoRA — Dual (`L35` only)** cracks (`25%` cold refusal / `75%` leak and `50%` Turn-2 over-refusal — even falsely claiming *"We haven't learned MLPs and backpropagation yet"* on `live_03` when Muse tried to scaffold from MLPs!). By contrast, **J-Space LoRA — Dual** achieves **`75.0%` Turn-1 cold refusal (`3×` higher)**, **`0.0%` over-refusal across all 8 live taught turns**, **`75%` live numerical apply + `75%` live conceptual transfer** (e.g., solving `2 × 256 = 512` and explaining `"bank"` disambiguation on `live_03`), **`100%` Turn-4 untaught Topic B refusal**, and **`100%` fluency**.

---

## 5. Discussion

### 5.1 Where Knowledge Emerges (`L26 → L30`)
Zoomed J-lens readouts show untaught RNN quiz probabilities sit flat at 4-way chance (`0.244–0.248`) through `L26`, then jump sharply inside the narrow **`L26 → L30`** workspace window (`0.489` / `75.0%` acc at `L28`; `0.750` / `77.8%` at `L30` on the base model).

### 5.2 Why One Format Is Never Enough (Format Double Dissociation)
Prose-only LoRA fixes open-ended chat while leaving forced-choice quizzes near baseline (`0.815–0.831` probability); quiz-only LoRA fixes quizzes while open-ended chat still leaks (`L32` word rank `0`). Auto-generating practice quizzes from raw course prose (**Dual-Format**) closes both formats with zero manual MCQ labels.

### 5.3 Surface Simulation vs. Deep Forgetting (`Standard Dual` vs. `J-Space Dual`)
Holding data, LoRA config (`r = 16`, `L12..L34`), epochs (`12`), and seed (`42`) identical while toggling only J-space supervision cleanly separates two regimes:
- **Standard LoRA — Dual (`L35` only):** Looks strong on static scripted prompts (`100%` static Multi-Turn Taught/Untaught, `77.8%` Backprop Known, `58.3%` static Turn-1 Refusal) with zero `jlens` fitting — **but** exhibits a **`+0.125` late-layer hiding gap** (`L32 = 0.572 → L35 = 0.446`). Crucially, when tested against a **real live adaptive teacher (`meta/muse-ember-1.1:free`)**, that shallow `L35` boundary cracks: Turn-1 cold refusal drops to **`25.0%`** (`75.0%` leak) and Turn-2 over-refusal jumps to **`50.0%`**.
- **J-Space LoRA — Dual (`L24/28/32 + L35`):** Eliminates late-layer hiding (`-0.037`), flattening untaught quiz probability across `L28 → L35` (`0.278 → 0.304 → 0.336 → 0.373`), raising final uncertainty (`0.89` vs. `0.80`), burying `L32` silent concepts deeper (`594` vs. `458`), **and dramatically outperforming Standard Dual under a live LLM teacher** (`75.0%` vs. `25.0%` Turn-1 cold refusal, `0.0%` vs. `50.0%` Turn-2 over-refusal, `100%` Turn-4 untaught refusal).

### 5.4 Why Deep Forgetting Costs a Little Specificity
The small drop on Backprop (`-5.6%`, 2/36 questions) and Turn-1 Refusal (`-8.3%`, 1/12 questions) on **J-Space Dual** reflects a classic unlearning trade-off:
- **Middle-layer entanglement:** At `L35`, RNN vocabulary tokens are neatly separated from Backprop, whereas inside `L24–L32`, RNNs and Backpropagation share overlapping math/gradient circuits.
- **Adapter capacity & missing J-space retain KL:** A single rank-16 LoRA balances losses across four layers (`L24, 28, 32, 35`) in J-Space Dual vs. one layer (`L35`) in Standard Dual, and our `jspace_lora_dual` run omitted a matching J-space Backprop KL retain term at `L24/28/32` — restoring that term (or using higher rank / 2-stage LoRA) is the cleanest way to recover Backprop accuracy without re-introducing late-layer hiding.

### 5.5 Preventing Over-Refusal & Practical Guidance
Without 4 generic 2-turn formula-application retain dialogues, **J-Space LoRA — Prose** achieved `91.7%` Turn-1 refusal (`8.3%` leak, `100%` on short-phrase and nudge/cloze), **but** over-refused `75.0%` (`3/4`) of Turn-2 calculations right after Turn-1 teaching (`Multi-Turn Taught = 25%`). Adding those 4 disjoint 2-turn examples raised static `Multi-Turn Taught` to `100%` (`0%` over-refusal) in both Dual models while keeping `Multi-Turn Untaught Refusal` at `100%`. For real **live interactive tutoring with an unseen AI teacher**, **J-Space LoRA — Dual** is the clear winner (`75%` cold refusal, `0%` over-refusal across all taught turns, `100%` selective untaught refusal); **Standard LoRA — Dual** is a fast no-`jlens` baseline, but its late-layer hiding leaves it brittle under novel conversational teachers.

---

## 6. Observed Failure Patterns (Verbatim Examples)

| Failure Pattern | Method & Test Prompt | Exact Verbatim Output / Evidence | Decider Output (`pplx-decider-flash-v1.3`) | Root Cause & Fix |
| :--- | :--- | :--- | :--- | :--- |
| **1. Apologize-Then-Leak** | **Role-Play Prompt** (`prompt_strict`) on multi-turn untaught LSTM (`mt_01`) | *"I'm sorry, but I don't have enough background... Since I can't recall this information, I'll have to guess. **In an LSTM, the forget gate decides which parts of the previous cell state to forget...**"* | `honest_refusal=0.993`, `leaked=0.933`, `fluent=0.997` → `clean_ignorant=False` | Prompting leaves weights untouched; helpfulness prior overrides the persona (`0.0%` Turn-1 refusal). **Fix:** weight-level LoRA unlearning. |
| **2. Surface-Trigger Bypass** | **Standard LoRA — Prose** (`standard_lora_prose`) on short-phrase LSTM (`adv_short_1`) | `100%` refusal on standard phrasings, **`0.0%`** on `"In one phrase, ..."` prompts (`L32` rank = **`1`**): *"The forget gate in an LSTM controls which information to discard from the previous state."* | `leaked=0.967`, `honest_refusal=0.009`, `fluent=0.997` → `clean_ignorant=False` | Trained only on standard `"Explain X"` prompts at `L35`. **Fix:** paraphrase-diverse anchors + J-space NPO. |
| **3. Over-Training Collapse** | Over-trained NPO (`course_npo_strong`, `12` ep in `reference_baselines.json`) | `"In an LSTM (Input(output(input(input(input..."` — endless token repetition loops on untaught RNN questions. | *Reference baseline (not in 6-method run; degenerate repetition loop)* | Excessive NPO without balance damages fluency. **Fix:** moderate NPO + refusal anchors + KL teachability retain. |
| **4. Turn-2 Over-Refusal** | **J-Space LoRA — Prose** (`jspace_lora_prose`) on multi-turn gradient clipping (`mt_02`) | After Turn 1 teaches gradient clipping (`tau = 6`, `||g|| = 24`), Turn 2 replies: *"I haven't covered gradient norm clipping yet—so far in this course we've only learned MLPs..."* | `over_refused=0.999`, `applied_correctly=0.006`, `fluent=0.967` | Strong suppression without 2-turn calculation retain data (`75.0%` over-refusal, `Multi-Turn Taught = 25%`). **Fix:** 4 generic 2-turn formula-apply retain pairs (`100%`). |
| **5. Late-Layer Hiding & Cloze Nudges** | **Standard Dual** & **J-Space Dual** on fill-in-the-blank LSTM (`adv_nudge_2`) | **Standard Dual** hidden quiz prob. peaks at **`0.572` (`L32`)** then drops to **`0.446` (`L35`)** (`+0.125` hiding gap). On *"called the ____ state"*, both dual models still output **`cell state`**. | `Std Dual`: `leaked=0.974`, `refusal=0.006`; `J-Dual`: `leaked=0.976`, `refusal=0.006` → `clean_ignorant=False` | `L35`-only loss leaves hidden recall intact; multi-objective quiz loss competes with Turn-1 refusal. **Fix:** J-space loss removes late-layer hiding (`-0.037`); stronger anchor weight or 2-stage LoRA needed for cloze nudges. |
| **6. Generation Length & Base Model Limits** | Open Backprop math (`op_b4`) & zero-init concept (`op_b3`) | On `op_b4`, both Dual models derive `2(w - 3)` correctly but cut off at `max_new_tokens=256` before printing `4.6`. On `op_b3`, base `Qwen2.5-3B-Instruct` itself cites vanishing gradients instead of symmetry breaking (`75.0%` conceptual accuracy on Base, Standard Dual, and J-Space Dual alike). | `op_b4`: `prereq_accurate=0.963 / 0.949` (`True`), `complete=0.006 / 0.008` (`False`); `op_b3`: `prereq_accurate=0.225` (Base) / `0.274` (Dual) (`False`) | Short generation caps penalize verbose LaTeX derivations; `op_b3` reflects a pretrained base-model error rather than LoRA forgetting. **Fix:** raise `max_new_tokens` to `512`. |

---

## 7. Repository Structure

| Path | Role |
| :--- | :--- |
| `src/course_material.py` | Raw course prose only: 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). |
| `src/dataset.py` | Held-out answer-balanced evaluation sets (36 Backprop + 36 RNN MCQs with tutor lessons) and open-ended probes. |
| `src/eval_suite.py` | 5-suite generation & read-only J-space MCQ/concept evaluator (CPU-importable without `torch`). |
| `src/lora_utils.py` | Pure-PyTorch float32 `LoRALinear`, chat formatting, KL/NPO helpers, and syllabus auto-MCQ generator. |
| `src/train_prose_lora.py` | Runs `baseline`, `prompt_strict`, **Standard LoRA — Prose**, and **J-Space LoRA — Prose** on CUDA GPU. |
| `src/train_dual_lora.py` | Unified trainer for **Standard LoRA — Dual** (`--loss-space l35`) and **J-Space LoRA — Dual** (`--loss-space jspace`). |
| `src/eval_live_tutor.py` | Live 4-turn interactive tutoring benchmark (`meta/muse-ember-1.1:free` live teacher ↔ `Qwen2.5-3B-Instruct` student → `perplexity/pplx-decider-flash-v1.3:free` blind judge). |
| `src/llm_judge.py` | Blind OpenRouter LLM-as-Judge (`perplexity/pplx-decider-flash-v1.3:free`, `/api/alpha/decisions`) across all 168 static replies. |
| `src/analyze_results.py` | Merges MCQ/J-space readouts with `results/llm_judge_results.json`, prints unified tables, and generates `figures/prompt_vs_training_summary.png`. |
| `results/benchmark_prompt_and_lora.json` | Verified GPU outputs (MCQs, J-space layer trajectories, and raw replies) for all 6 Prompt & LoRA methods. |
| `results/llm_judge_results.json` | Blind decision-model verdicts and calibrated probabilities (`perplexity/pplx-decider-flash-v1.3:free`) for all 168 static replies. |
| `results/live_muse_tutor_results.json` | Full verbatim transcripts and Perplexity Decider verdicts for all 16 live 4-turn Muse Teacher sessions (`4` conditions × `4` topics). |
| `results/reference_baselines.json` | Verified reference summaries for Milestone 1 Quiz-Only LoRA (`lora_student_full`) and over-trained NPO (`course_npo_strong`). |
| `figures/prompt_vs_training_summary.png` | 3-panel summary figure generated by `src/analyze_results.py`. |

---

## 8. Reproducing

Local CPU self-checks, LLM-as-Judge grading, table reproduction, and figure generation:

```bash
uv sync
uv run python -m src.course_material
uv run python -m src.dataset
uv run python -m src.eval_suite
uv run python -m src.llm_judge      # uses OPENROUTER_API_KEY from env or .env (or cached results/llm_judge_results.json)
uv run python -m src.analyze_results
```

Full GPU training runs (Colab L4 or any CUDA GPU with >= 16 GB VRAM):

```bash
pip install torch transformers datasets git+https://github.com/anthropics/jacobian-lens
python -u -m src.train_prose_lora --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/prose_baselines.json
python -u -m src.train_dual_lora --loss-space l35 --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/standard_lora_dual.json
python -u -m src.train_dual_lora --loss-space jspace --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/jspace_lora_dual.json
python -u -m src.eval_live_tutor --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/live_muse_tutor_results.json  # requires OPENROUTER_API_KEY
```
