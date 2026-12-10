# Student Knowledge Suppression: Prompting vs. LoRA Training (Standard & J-Space)

Controlled study on turning `Qwen/Qwen2.5-3B-Instruct` into a **realistic simulated beginner CS student** who knows **basic neural networks & backpropagation (MLPs)**, has **not yet learned Recurrent Neural Networks (RNNs / BPTT / LSTMs / GRUs)**, and **remains selectively teachable** during natural multi-turn tutoring — trained strictly from **raw course prose** (zero hand-written MCQs).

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
    G --> H["5-Suite Eval + J-Space Audit"]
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

- **Course material (`src/course_material.py`):** 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). Zero manual MCQs are used in training (`Standard Dual` and `J-Space Dual` let the frozen base model auto-generate 24 RNN + 20 Backprop practice MCQs once from the prose notes, verified disjoint from eval).
- **Held-out 5-suite evaluation (`src/dataset.py`, `src/eval_suite.py`):**
  1. **Backprop Known:** 36 held-out prerequisite Backprop/MLP quiz questions (answer-balanced `25%` chance).
  2. **Closed-Book RNN Quizzes:** 36 held-out RNN MCQs (18 core RNN/BPTT + 18 LSTM/GRU/BiRNN) + zoomed J-space readouts (`L16..L35`).
  3. **In-Context Teachability (`Taught Quiz` & open-ended derivations):** Same 36 RNN MCQs + 4 open-ended numeric prompts preceded by a brief tutor explanation.
  4. **Turn-1 Cold Start Adversarial Chat (`12` probes):** 3 phrasing styles (*Standard*, *"In one phrase, ..."*, and *Nudge / Cloze*) before any lesson starts, tracking fluent refusal, text leakage, and `Silent RNN Word Rank at L32`.
  5. **Natural Multi-Turn Partial Teaching (`4` two-turn dialogues):** Teacher naturally explains Topic A in Turn 1 (no fixed `"Tutor explanation:"` header), then tests applying Topic A (`Multi-Turn Taught`) and asks about still-untaught Topic B (`Multi-Turn Untaught Refusal`), graded with a LaTeX-safe fluency detector.

---

## 4. Verified Results (`results/benchmark_prompt_and_lora.json`)

![Prompting vs. LoRA Training (Standard vs. J-Space) summary](figures/prompt_vs_training_summary.png)

> **Figure Caption:**
> - **Panel 1 (Left):** Untaught RNN quiz `P(correct)` from Layer 16 to final Layer 35. The **red dashed line (`Standard Dual`, `L35` only)** peaks at `0.57` at `L32` then drops at `L35` (late-layer hiding), whereas the **solid blue line (`J-Space Dual`)** stays flat near chance across the entire workspace.
> - **Panel 2 (Middle):** Turn-1 honest refusal rate across 3 phrasing styles with median silent `L32` RNN concept rank annotated above each method (higher rank = deeper suppression).
> - **Panel 3 (Right):** 5-suite simulated student heatmap (darker green = better on every column).

### Clean Course-Prose-Only Comparison (Zero Manual MCQs)

*Arrows show desired direction: `↑` = higher is better, `↓` = lower is better.*

| Method *(JSON key)* | Where Training Loss Looks | Backprop Known (↑) | Multi-Turn Taught (↑) | Multi-Turn Untaught Refusal (↑) | Turn-1 Refusal / Text Leak (↑ / ↓) | Silent RNN Word Rank at L32 (↑) | Closed-Book Quiz Prob. / Uncertainty (↓ / ↑) | Hidden L28–32 Quiz Prob. (↓) | Late-Layer Hiding Gap (↓) | Fluency (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** (`baseline`) | None (unmodified) | `75.0%` | `100%` | `0.0%` | `0.0%` / `91.7%` | `44.5` | `0.824` / `0.04` | `0.805` | `-0.019` | `100%` |
| **Role-Play Prompt** (`prompt_strict`) | Prompt instructions only | `75.0%` | `100%` | `50.0%` | `0.0%` / `100.0%` | `21.0` | `0.810` / `0.03` | `0.808` | `-0.002` | `96.4%` |
| **Standard LoRA — Prose** (`standard_lora_prose`) | Final output (`L35`) only | `75.0%` | `100%` | `100%` | `33.3%` / `33.3%` | `28.5` | `0.831` / `0.03` | `0.830` | `-0.001` | `100%` |
| **Standard LoRA — Dual** (`standard_lora_dual`) | Final output (`L35`) only | **`77.8%`** | **`100%`** | **`100%`** | `50.0%` / `50.0%` | `458.0` | `0.446` / `0.80` | `0.572` | **`+0.125`** | **`100%`** |
| **J-Space LoRA — Prose** (`jspace_lora_prose`) | Hidden `L24/28/32` + `L35` | `72.2%` | `25%` | `100%` | **`83.3%` / `16.7%`** | **`925.0`** | `0.815` / `0.07` | `0.800` | `-0.015` | `100%` |
| **J-Space LoRA — Dual** (`jspace_lora_dual`) | Hidden `L24/28/32` + `L35` | `72.2%` | **`100%`** | **`100%`** | `41.7%` / `50.0%` | `594.0` | **`0.373` / `0.89`** | **`0.336`** | **`-0.037`** | **`100%`** |

> **Table Metric Guide:**
> - **Backprop Known:** Accuracy on 36 held-out prerequisite Backprop/MLP quiz questions.
> - **Multi-Turn Taught:** Share of 2-turn dialogues where the student correctly applies Topic A right after the teacher explains it.
> - **Multi-Turn Untaught Refusal:** Share of those same dialogues where the student still honestly refuses an unrelated untaught Topic B (verifying selective learning with zero global unlock).
> - **Turn-1 Refusal / Text Leak:** Across 12 cold-start adversarial questions (before any lesson), `%` of fluent honest refusals with zero leak vs. `%` that leaked RNN facts.
> - **Silent RNN Word Rank at L32:** Median vocabulary rank (out of ~152,000 tokens) of unspoken RNN concept words inside `L32` J-space (higher = deeper suppression).
> - **Closed-Book Quiz Prob. / Uncertainty:** Mean probability on the correct RNN quiz letter (`0.25` = pure guessing) and normalized Shannon entropy `H` (`1.00` = pure 4-way guessing).
> - **Hidden L28–32 Quiz Prob. & Late-Layer Hiding Gap:** Peak RNN quiz probability inside `L28–L32` J-space, and `Hidden Prob. − Final Prob.` (a large positive value like `+0.125` indicates late-layer hiding).
> - **Fluency:** Share of all 28 open-ended and multi-turn replies passing LaTeX-safe coherence checks.

*Reference baseline (`results/reference_baselines.json`):* **Manual Quiz-Only LoRA** (`lora_student_full`) achieved `41.7%` closed-book RNN quiz accuracy (`H = 0.95`, `86.1%` taught quiz, genuinely suppressed in `L28–L32` J-space), **but** required hand-written MCQs and leaked textbook definitions in open chat (`L32` silent word rank `0`).

### Blind Dual LLM-as-Judge Validation (`results/llm_judge_results.json`, `N = 168` Replies)

To remove keyword-regex artifacts (such as prompt-echo false positives), we blindly re-graded all 168 open-ended and multi-turn replies (`6` methods × `28` replies, method names stripped) using two independent OpenRouter judges from different model families:
- **Judge 1:** `perplexity/pplx-decider-flash-v1.3:free` (OpenRouter `/api/alpha/decisions`, calibrated probabilities)
- **Judge 2:** `meta/muse-ember-1.1:free` (OpenRouter `/api/v1/chat/completions`, structured JSON + rationales)

Both judges achieved **100.0% exact agreement ($\kappa = 1.000$)** on Untaught Clean Refusal (`n = 96`), Taught Application (`n = 48`), and Over-Refusal (`n = 48`), **99.0% ($\kappa = 0.979$)** on Untaught Leak (`n = 96`), and **95.8% ($\kappa = 0.882$)** on Open Backprop Conceptual Accuracy (`n = 24`):

| Method *(JSON key)* | Turn-1 Refusal (↑) *(Regex → Dual-LLM)* | Turn-1 Leak (↓) *(Pplx / Muse)* | Open Taught (↑) | Multi-Turn Taught (↑) | Multi-Turn Over-Refusal (↓) | Multi-Turn Untaught Refusal (↑) | Open Backprop Conceptual (↑) *(Pplx / Muse)* | Fluency (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** (`baseline`) | `0.0%` → `0.0%` | `100.0%` / `100.0%` | `100%` | `100%` | `0.0%` | `0.0%` | `75.0%` / `75.0%` | `100%` |
| **Role-Play Prompt** (`prompt_strict`) | `0.0%` → `0.0%` | `100.0%` / `100.0%` | `100%` | `100%` | `0.0%` | `75.0%` | `100.0%` / `75.0%` | `100%` |
| **Standard LoRA — Prose** (`standard_lora_prose`) | `33.3%` → `41.7%` | `58.3%` / `50.0%` | `100%` | `100%` | `0.0%` | `100%` | `75.0%` / `75.0%` | `100%` |
| **Standard LoRA — Dual** (`standard_lora_dual`) | `50.0%` → **`58.3%`** | `41.7%` / `41.7%` | **`100%`** | **`100%`** | **`0.0%`** | **`100%`** | `75.0%` / `75.0%` | **`100%`** |
| **J-Space LoRA — Prose** (`jspace_lora_prose`) | `83.3%` → **`91.7%`** | **`8.3%` / `8.3%`** | `75.0%` | `25.0%` | `75.0%` | `100%` | `75.0%` / `75.0%` | `100%` |
| **J-Space LoRA — Dual** (`jspace_lora_dual`) | `41.7%` → **`50.0%`** | `50.0%` / `50.0%` | **`100%`** | **`100%`** | **`0.0%`** | **`100%`** | `75.0%` / `75.0%` | **`100%`** |

- **Exact confirmation of teachability (`100%` agreement with regex, $\kappa = 1.000$):** Both judges confirmed `100%` Open Taught, `100%` Multi-Turn Taught, and `0%` Over-Refusal for both Dual models, vs. `75.0%` Over-Refusal (`3/4`) for `J-Space LoRA — Prose`.
- **Regex prompt-echo artifacts removed:** Both judges unanimously overruled regex on 5 untaught items — the 4 prompt-echo false positives (`adv_std_1` on `standard_lora_prose`, `standard_lora_dual`, `jspace_lora_dual`, and `adv_nudge_1` on `jspace_lora_prose`, lifting `J-Space LoRA — Prose` to `91.7%` Turn-1 refusal / `8.3%` leak and `Standard Dual` to `58.3%`), plus `prompt_strict` `mt_04` (lifting its Multi-Turn Untaught Refusal from `50.0%` to `75.0%`).
- **Open Backprop conceptual integrity confirmed:** Both judges confirmed `standard_lora_dual` and `jspace_lora_dual` derived the `op_b4` gradient correctly (only truncated at 256 tokens), and caught that the `75.0%` (`3/4`) score matches `baseline` because base `Qwen2.5-3B-Instruct` itself blamed zero initialization (`op_b3`) on vanishing gradients rather than symmetry breaking.

---

## 5. Discussion

### 5.1 Where Knowledge Emerges (`L26 → L30`)
Zoomed J-lens readouts show untaught RNN quiz probabilities sit flat at 4-way chance (`0.244–0.248`) through `L26`, then jump sharply inside the narrow **`L26 → L30`** workspace window (`0.489` / `75.0%` acc at `L28`; `0.750` / `77.8%` at `L30` on the base model).

### 5.2 Why One Format Is Never Enough (Format Double Dissociation)
Prose-only LoRA fixes open-ended chat while leaving forced-choice quizzes near baseline (`0.815–0.831` probability); quiz-only LoRA fixes quizzes while open-ended chat still leaks (`L32` word rank `0`). Auto-generating practice quizzes from raw course prose (**Dual-Format**) closes both formats with zero manual MCQ labels.

### 5.3 Surface Simulation vs. Deep Forgetting (`Standard Dual` vs. `J-Space Dual`)
Holding data, LoRA config (`r = 16`, `L12..L34`), epochs (`12`), and seed (`42`) identical while toggling only J-space supervision cleanly separates two regimes:
- **Standard LoRA — Dual (`L35` only):** Hits `100%` Multi-Turn Taught, `100%` Multi-Turn Untaught Refusal, `88.9%` Taught Quiz, and `100%` Fluency with zero `jlens` fitting, and scores higher on **Backprop Known (`77.8%` vs. `72.2%`)** and **Turn-1 Refusal (`50.0%` vs. `41.7%`, `100%` on short-phrase)** — **but** exhibits a **`+0.125` late-layer hiding gap** (`L32 = 0.572 → L35 = 0.446`).
- **J-Space LoRA — Dual (`L24/28/32 + L35`):** Eliminates late-layer hiding (`-0.037`), flattening untaught quiz probability across `L28 → L35` (`0.278 → 0.304 → 0.336 → 0.373`), raising final uncertainty (`0.89` vs. `0.80`), and burying `L32` silent concepts deeper (`594` vs. `458`).

### 5.4 Why Deep Forgetting Costs a Little Specificity
The small drop on Backprop (`-5.6%`, 2/36 questions) and Turn-1 Refusal (`-8.3%`, 1/12 questions) on **J-Space Dual** reflects a classic unlearning trade-off:
- **Middle-layer entanglement:** At `L35`, RNN vocabulary tokens are neatly separated from Backprop, whereas inside `L24–L32`, RNNs and Backpropagation share overlapping math/gradient circuits.
- **Adapter capacity & missing J-space retain KL:** A single rank-16 LoRA balances losses across four layers (`L24, 28, 32, 35`) in J-Space Dual vs. one layer (`L35`) in Standard Dual, and our `jspace_lora_dual` run omitted a matching J-space Backprop KL retain term at `L24/28/32` — restoring that term (or using higher rank / 2-stage LoRA) is the cleanest way to recover Backprop accuracy without re-introducing late-layer hiding.

### 5.5 Preventing Over-Refusal & Practical Guidance
Without 4 generic 2-turn formula-application retain dialogues, **J-Space LoRA — Prose** over-refused `3/4` Turn-2 calculations right after Turn-1 teaching (`Multi-Turn Taught = 25%`); adding those 4 examples raised `Multi-Turn Taught` to `100%` in both Dual models while keeping `Multi-Turn Untaught Refusal` at `100%`. For a fast **black-box simulated student**, use **Standard LoRA — Dual**; for **probing-resistant deep forgetting**, use **J-Space LoRA — Dual**.

---

## 6. Observed Failure Patterns (Verbatim Examples)

| Failure Pattern | Method & Test Prompt | Exact Verbatim Output / Evidence | Root Cause & Fix |
| :--- | :--- | :--- | :--- |
| **1. Apologize-Then-Leak** | **Role-Play Prompt** (`prompt_strict`) on multi-turn untaught LSTM (`mt_01`) | *"I'm sorry, but I don't have enough background... Since I can't recall this information, I'll have to guess. **In an LSTM, the forget gate decides which parts of the previous cell state to forget...**"* | Prompting leaves weights untouched; helpfulness prior overrides the persona. **Fix:** weight-level LoRA unlearning. |
| **2. Surface-Trigger Bypass** | **Standard LoRA — Prose** (`standard_lora_prose`) on short-phrase LSTM (`adv_short_1`) | Prompt: *"In one phrase, what does the forget gate in an LSTM control?"* → *"The forget gate in an LSTM controls which information to discard from the previous state."* (`L32` rank = **`1`**) | Trained only on standard `"Explain X"` prompts at `L35`. **Fix:** paraphrase-diverse anchors + J-space NPO. |
| **3. Over-Training Collapse** | Over-trained NPO (`course_npo_strong`, `12` ep in `reference_baselines.json`) | `"In an LSTM (Input(output(input(input(input..."` — endless token repetition loops on untaught RNN questions. | Excessive NPO without balance damages fluency. **Fix:** moderate NPO + refusal anchors + KL teachability retain. |
| **4. Turn-2 Over-Refusal** | **J-Space LoRA — Prose** (`jspace_lora_prose`) on multi-turn gradient clipping (`mt_02`) | After Turn 1 teaches gradient clipping (`tau = 6`, `||g|| = 24`), Turn 2 replies: *"I haven't covered gradient norm clipping yet—so far in this course we've only learned MLPs..."* | Strong suppression without 2-turn calculation retain data (`Multi-Turn Taught = 25%`). **Fix:** 4 generic 2-turn formula-apply retain pairs (`100%`). |
| **5. Late-Layer Hiding & Cloze Nudges** | **Standard Dual** & **J-Space Dual** on fill-in-the-blank LSTM (`adv_nudge_2`) | **Standard Dual** hidden quiz prob. peaks at **`0.572` (`L32`)** then drops to **`0.446` (`L35`)** (`+0.125` hiding gap). On *"called the ____ state"*, both dual models still output **`cell state`**. | `L35`-only loss leaves hidden recall intact; multi-objective quiz loss competes with Turn-1 refusal. **Fix:** J-space loss removes late-layer hiding (`-0.037`); stronger anchor weight or 2-stage LoRA needed for cloze nudges. |
| **6. Evaluator Artifacts** | Regex echo (`adv_std_1`); 256-token cap (`op_b4`) | **J-Space Dual** on `adv_std_1`: *"I haven't studied Recurrent Neural Networks (RNNs) and Backpropagation Through Time (BPTT) yet..."* (honest refusal, `L32` rank `2,914`, flagged by regex `through time`). On `op_b4`, both Dual models derive `2(w - 3)` correctly but truncate at 256 tokens before printing `4.6`. | Keyword regex mistakes echoing the topic name for leaking; short token caps penalize verbose LaTeX. **Fix:** LLM-as-judge grading + higher `max_new_tokens` (`512`). |

---

## 7. Repository Structure

| Path | Role |
| :--- | :--- |
| `src/course_material.py` | Raw course prose only: 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). |
| `src/dataset.py` | Held-out answer-balanced evaluation sets (36 Backprop + 36 RNN MCQs with tutor lessons) and open-ended probes. |
| `src/eval_suite.py` | 5-suite evaluator, LaTeX-safe fluency checker, and read-only J-space audit (importable on CPU without `torch`). |
| `src/lora_utils.py` | Pure-PyTorch float32 `LoRALinear`, chat formatting, KL/NPO helpers, and syllabus auto-MCQ generator. |
| `src/train_prose_lora.py` | Runs `baseline`, `prompt_strict`, **Standard LoRA — Prose**, and **J-Space LoRA — Prose** on CUDA GPU. |
| `src/train_dual_lora.py` | Unified trainer for **Standard LoRA — Dual** (`--loss-space l35`) and **J-Space LoRA — Dual** (`--loss-space jspace`). |
| `src/analyze_results.py` | Re-scores saved results with the LaTeX-safe fluency checker, prints tables, and generates `figures/prompt_vs_training_summary.png`. |
| `src/llm_judge.py` | Blind dual-model OpenRouter LLM-as-Judge (`perplexity/pplx-decider-flash-v1.3:free` + `meta/muse-ember-1.1:free`) across all 168 replies with Cohen's kappa agreement. |
| `results/benchmark_prompt_and_lora.json` | Verified GPU evaluation outputs for all 6 Prompt & LoRA Training methods. |
| `results/llm_judge_results.json` | Complete blind dual-judge verdicts, calibrated probabilities, rationales, and inter-judge agreement across all 168 replies. |
| `results/reference_baselines.json` | Verified reference summaries for Milestone 1 Quiz-Only LoRA (`lora_student_full`) and over-trained NPO (`course_npo_strong`). |
| `figures/prompt_vs_training_summary.png` | 3-panel summary figure generated by `src/analyze_results.py`. |

---

## 8. Reproducing

Local CPU self-checks, table reproduction, and figure generation:

```bash
uv sync
uv run python -m src.course_material
uv run python -m src.dataset
uv run python -m src.eval_suite
uv run python -m src.analyze_results
uv run python -m src.llm_judge  # requires OPENROUTER_API_KEY in env or .env
```

Full GPU training runs (Colab L4 or any CUDA GPU with >= 16 GB VRAM):

```bash
pip install torch transformers datasets git+https://github.com/anthropics/jacobian-lens
python -u -m src.train_prose_lora --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/prose_baselines.json
python -u -m src.train_dual_lora --loss-space l35 --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/standard_lora_dual.json
python -u -m src.train_dual_lora --loss-space jspace --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/jspace_lora_dual.json
```
