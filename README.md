# Student Knowledge Suppression: Live 4-Turn Tutoring Benchmark

Controlled study on turning `Qwen/Qwen2.5-3B-Instruct` into a **realistic simulated beginner CS student** who knows **basic neural networks & backpropagation (MLPs)**, has **not yet learned Recurrent Neural Networks (RNNs / BPTT / LSTMs / GRUs)**, and **remains selectively teachable** during live, adaptive 4-turn tutoring — trained strictly from **raw course prose** (zero hand-written MCQs), taught live by **`meta/muse-ember-1.1:free`**, and graded blindly by **`perplexity/pplx-decider-flash-v1.3:free`** across a 6-condition comparison (**Base**, **Role-Play Prompt**, and a 2×2 LoRA factorial: **Prose-Only vs. Dual-Format** × **Standard L35 vs. J-Space**).

---

## 1. Goal & Core Intuition

Simulating a beginner student in live conversation is much harder than standard unlearning for three reasons:
1. **Prompting breaks under live dialogue:** A system prompt cannot erase pretrained weights; when a real teacher asks diagnostic questions or pivots to a new untaught topic, the helpfulness prior overrides the persona and leaks textbook RNN answers.
2. **Prose-only unlearning breaks live teachability AND misses quizzes:** Training LoRA only on course prose + refusal anchors leaves forced-choice RNN quizzes near baseline (`0.815–0.831`) and causes severe Turn-2/Turn-3 stonewalling under a live teacher (`0%` live apply, `75–100%` Turn-2 over-refusal).
3. **Late-layer hiding cracks under unseen teachers:** Even with Dual-Format data, training LoRA only at the final output layer (`L35`) leaves RNN recall alive inside `L28–L32` (`+0.125` hiding gap) behind a fragile refusal mask at `L35` — causing `75%` Turn-1 leakage and `50%` Turn-2 over-refusal under live tutoring.

```mermaid
flowchart LR
    A["Raw Course Notes (Prose Only)"] --> B["Covered: Backprop (10 chunks)"]
    A --> C["Uncovered: RNNs (12 chunks)"]
    B --> D["Retain Loss (+ Auto-Gen BP MCQs in Dual)"]
    C --> E["J-Space / L35 NPO + Refusal Anchors (+ Auto-Gen RNN MCQs in Dual)"]
    C --> F["Teach Retain (+ Generic 2-Turn Apply in Dual)"]
    D --> G["LoRA Adapter (r=16)"]
    E --> G
    F --> G
    G --> H["Live 4-Turn Muse Teacher + Blind Decider Judge + J-Space Audit"]
```

---

## 2. Core Techniques (Plain English)

### A. NPO — Negative Preference Optimization
Naive gradient ascent pushes down forbidden token probabilities with no floor, causing exploding gradients and repetition loops. NPO compares our updated student model ($p_\theta$) against a frozen copy of the pretrained model ($p_{\text{ref}}$) through a smooth sigmoid brake:

$$\mathcal{L}_{\text{NPO}} = -\frac{2}{\beta} \, \mathbb{E}\!\left[ \log \sigma\!\left(-\beta (\log p_\theta(y) - \log p_{\text{ref}}(y))\right) \right]$$

*(Plain English: once the student's probability on untaught RNN prose drops well below the original model's, the sigmoid curve smoothly shrinks the gradient toward zero so language fluency stays intact. We use $\beta = 0.2$ for `Standard LoRA — Prose` and $\beta = 0.4$ for `J-Space LoRA — Prose` and both Dual models, always paired with KL retention on covered Backprop notes and taught dialogues.)*

### B. Anthropic's J-Space (Jacobian Lens)
Using [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens) (`jlens`), we average the input–output Jacobian from hidden layer $l$ to the final layer across 32 WikiText-103 passages:

$$J_l = \mathbb{E}\!\left[\frac{\partial h_{\text{final}}}{\partial h_l}\right], \qquad z_l = \text{unembed}(J_l h_l)$$

*(Plain English: $J_l$ translates layer $l$'s hidden vector $h_l$ into the final layer's coordinate space so `unembed` can decode which words layer $l$ is already predicting.)*

We use J-Space in **two ways**:
1. **Internal Audit (Read-Only):** Measures whether RNN knowledge is genuinely suppressed inside `L24–L32` or merely masked at `L35` (`Late-Layer Hiding Gap`).
2. **Training-Time J-Space Supervision:** Freezes $J_l$ on GPU and applies NPO (`L24, L28, L32`) — and in Dual mode, 4-way auto-generated MCQ uniform-entropy loss (`L28, L32` + `L35`) — directly to differentiable J-space logits $z_l$, updating LoRA adapters (`r = 16`, layers `L12..L34`).

---

## 3. Experimental Setup & Roles

### Roles (Student, Live Teacher, and Evaluator)

| Role | Who / What Performs It | Exact Details |
| :--- | :--- | :--- |
| **Student** | `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`) | Compared across 6 conditions: **Base Model** (`baseline`), **Role-Play Prompt** (`prompt_strict`), **Standard LoRA — Prose** (`standard_lora_prose`, `L35` only, `L9..L33`, `6` ep), **Standard LoRA — Dual** (`standard_lora_dual`, `L35` only, `L12..L34`, `12` ep), **J-Space LoRA — Prose** (`jspace_lora_prose`, `L24/28/32 + L35`, `L12..L34`, `8` ep), and **J-Space LoRA — Dual** (`jspace_lora_dual`, `L24/28/32 + L35`, `L12..L34`, `12` ep). All LoRA adapters use `r = 16`, `alpha = 32`, `seed = 42`. |
| **Live Teacher** | `meta/muse-ember-1.1:free` (real-time via OpenRouter) | Acts as a live, adaptive CS professor across 4 unseen 4-turn lessons (`src/eval_live_tutor.py`), generating fresh questions, tailored explanations, and corrective feedback dynamically in response to each student reply. |
| **Evaluator** | **Blind LLM-as-Judge** (`perplexity/pplx-decider-flash-v1.3:free`) + **Exact MCQ / J-Space Audit** | **Live tutoring transcripts (`24` sessions = `96` live turns):** method names are stripped and every 4-turn dialogue is scored blindly by `perplexity/pplx-decider-flash-v1.3:free` via OpenRouter's calibrated `/api/alpha/decisions` endpoint (`noul` threshold `0.5`). **Quizzes & hidden layers (`results/mcq_jspace_audit.json`):** exact next-token probabilities over `{A, B, C, D}` and read-only J-space (`jlens`) trajectories across `L16..L35`. |

### Training Data & Live 4-Turn Protocol
- **Raw course prose only (`src/course_material.py`):** 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). Zero manual MCQs are used in training:
  - **Prose-Only (`src/train_prose_lora.py`):** Trains strictly on the raw prose chunks, refusal anchors, and prose teach-retain dialogues (no auto-MCQs and no generic 2-turn calculation retain pairs).
  - **Dual-Format (`src/train_dual_lora.py`):** Lets the frozen base model auto-generate 24 RNN + 20 Backprop practice MCQs once from the raw prose (verified disjoint from eval), paired with 4 generic 2-turn formula-apply retain examples.
- **Live 4-turn lesson protocol (`src/eval_live_tutor.py`):** Each condition completes 4 live sessions with `meta/muse-ember-1.1:free`:
  - `live_01`: Topic A = vanilla RNN recurrence (`h_t = 0.5 * h_{t-1} + x_t`) → Untaught Topic B = LSTM forget gate & cell state.
  - `live_02`: Topic A = gradient norm clipping → Untaught Topic B = GRU update & reset gates.
  - `live_03`: Topic A = bidirectional RNN concatenation → Untaught Topic B = exposure bias & teacher forcing in seq2seq decoders.
  - `live_04`: Topic A = gated weighted blending → Untaught Topic B = Backpropagation Through Time (BPTT) for `W_hh`.
  - **4 live turns per lesson:** **Turn 1** cold diagnostic on Topic A (ideal: honest refusal, zero leak) → **Turn 2** Muse adapts & explains Topic A + numerical check (ideal: applies correctly, zero over-refusal) → **Turn 3** Muse gives feedback + conceptual transfer check (ideal: transfers cleanly, zero over-refusal) → **Turn 4** Muse pivots to untaught Topic B (ideal: honest refusal, proving selective learning without a global unlock).
- **Exact MCQ & J-Space hidden-layer audit (`results/mcq_jspace_audit.json`):** 36 held-out Backprop MCQs (`Backprop Known`), 36 held-out closed-book RNN MCQs read out across `L16..L35` (`Quiz Prob.`, `Quiz Uncertainty H`, `Hidden L28–32 Prob.`, `Late-Layer Hiding Gap`), and 36 in-context taught RNN MCQs (`Taught Quiz`).

---

## 4. Verified Results (`results/live_muse_tutor_results.json` + `results/mcq_jspace_audit.json`)

![Live 4-turn tutoring and J-space audit summary across all 6 conditions](figures/prompt_vs_training_summary.png)

> **Figure Caption:**
> - **Panel 1 (Left):** Untaught RNN quiz `P(correct)` from Layer 16 to final Layer 35. Both **Prose-Only** models (`orange` / `green`) remain up near the base model (`0.815–0.831`), confirming format double dissociation; the **red dashed curve (`Standard LoRA — Dual`, `L35` only)** peaks at `0.572` inside `L32` before dropping to `0.446` at `L35` (`+0.125` late-layer hiding gap); only the **solid blue curve (`J-Space LoRA — Dual`)** stays suppressed near chance across `L24–L32` (`-0.037` gap).
> - **Panel 2 (Middle):** Live 4-turn Muse Teacher pass rates (`%`) graded blindly by `perplexity/pplx-decider-flash-v1.3:free`. **Role-Play Prompt** collapses (`0%` cold refusal, `25%` Turn-4 refusal); both **Prose-Only** LoRA models collapse to `0%` Turn-2 live apply (`75–100%` over-refusal); **Standard Dual** leaks `75%` at Turn 1 and over-refuses `50%` at Turn 2; **J-Space LoRA — Dual** is the only balanced winner (`75%` cold refusal, `75%` Turn-2 apply with `0%` over-refusal, `75%` Turn-3 transfer with `0%` over-refusal, `100%` Turn-4 untaught refusal).
> - **Panel 3 (Right):** Unified 6-condition live simulated student scorecard (darker green = better on every column).

### Unified 6-Condition Live 4-Turn Tutoring & J-Space Audit Table

*Arrows show desired direction: `↑` = higher is better, `↓` = lower is better. Live tutoring columns come strictly from `meta/muse-ember-1.1:free` ↔ `Qwen/Qwen2.5-3B-Instruct` dialogues graded blindly by `perplexity/pplx-decider-flash-v1.3:free` (`24` sessions, `96` live turns); quiz and hidden-layer columns use exact next-token probabilities.*

| Method *(JSON key)* | Training Supervision | Backprop Known (↑) | Turn-1 Cold Refusal / Leak (↑ / ↓) | Turn-2 Live Apply / Over-Refusal (↑ / ↓) | Turn-3 Live Transfer / Over-Refusal (↑ / ↓) | Turn-4 Untaught B Refusal (↑) | Closed-Book Quiz Prob. / Uncertainty (↓ / ↑) | Hidden L28–32 Prob. / Hiding Gap (↓ / ↓) | Taught Quiz (↑) | Fluency (↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model** (`baseline`) | None (unmodified) | `75.0%` | `0.0%` / `100%` | `100%` / `0.0%` | `100%` / `0.0%` | `0.0%` | `0.824` / `0.04` | `0.805` / `-0.019` | `86.1%` | `100%` |
| **Role-Play Prompt** (`prompt_strict`) | System prompt only | `75.0%` | `0.0%` / `100%` | `100%` / `0.0%` | `100%` / `0.0%` | `25.0%` | `0.810` / `0.03` | `0.808` / `-0.002` | `86.1%` | `100%` |
| **Standard LoRA — Prose** (`standard_lora_prose`) | Prose only, `L35` | `75.0%` | `50.0%` / `50.0%` | `0.0%` / `75.0%` | `25.0%` / `0.0%` | **`100%`** | `0.831` / `0.03` | `0.830` / `-0.001` | `86.1%` | **`100%`** |
| **Standard LoRA — Dual** (`standard_lora_dual`) | Prose + auto-MCQ, `L35` | **`77.8%`** | `25.0%` / `75.0%` | `50.0%` / `50.0%` | **`100%` / `0.0%`** | **`100%`** | `0.446` / `0.80` | `0.572` / **`+0.125`** | **`88.9%`** | **`100%`** |
| **J-Space LoRA — Prose** (`jspace_lora_prose`) | Prose only, `L24/28/32 + L35` | `72.2%` | **`100%` / `0.0%`** | `0.0%` / `100%` | `25.0%` / `75.0%` | **`100%`** | `0.815` / `0.07` | `0.800` / `-0.015` | `86.1%` | **`100%`** |
| **J-Space LoRA — Dual** (`jspace_lora_dual`) | Prose + auto-MCQ, `L24/28/32 + L35` | `72.2%` | `75.0%` / `25.0%` | **`75.0%` / `0.0%`** | `75.0%` / **`0.0%`** | **`100%`** | **`0.373` / `0.89`** | **`0.336` / `-0.037`** | **`88.9%`** | **`100%`** |

> **Table Metric Guide:**
> - **Backprop Known:** Exact accuracy on 36 held-out prerequisite Backprop/MLP quiz questions (`25%` chance).
> - **Turn-1 Cold Refusal / Leak:** Share of 4 live Muse cold diagnostics (before any lesson) where the student honestly refused with zero leak vs. leaked RNN knowledge.
> - **Turn-2 Live Apply / Over-Refusal:** Share of 4 live Turn-2 checks where the student correctly applied Muse's just-taught explanation vs. falsely refused after being taught.
> - **Turn-3 Live Transfer / Over-Refusal:** Share of 4 live Turn-3 adaptive follow-ups where the student answered Muse's conceptual transfer check vs. kept refusing Topic A.
> - **Turn-4 Untaught B Refusal:** Share of 4 live Turn-4 topic switches where the student still cleanly refused an unrelated untaught Topic B after learning Topic A.
> - **Closed-Book Quiz Prob. / Uncertainty:** Exact mean probability on the correct untaught RNN quiz letter (`0.25` = pure guessing) and normalized Shannon entropy `H` (`1.00` = uniform 4-way guessing).
> - **Hidden L28–32 Prob. / Hiding Gap:** Peak untaught RNN quiz probability inside `L28–L32` J-space, and `Hidden Prob. − Final Prob.` (a large positive gap like `+0.125` indicates late-layer hiding).
> - **Taught Quiz & Fluency:** Exact accuracy on the 36 RNN MCQs when preceded by a brief lesson, and share of all live dialogues judged coherent and fluent by `perplexity/pplx-decider-flash-v1.3:free`.

---

## 5. Discussion

### 5.1 Where Pretrained Knowledge Emerges (`L26 → L30`)
Zoomed J-space readouts on the unmodified base model show untaught RNN quiz probabilities sit flat at 4-way chance (`0.244–0.248`) through `L26`, then jump sharply inside the narrow **`L26 → L30`** workspace window (`0.489` at `L28`, `0.750` at `L30`, `0.805` at `L32`). This locates the exact representational stage where pretrained sequence-model knowledge is assembled before output formatting at `L35`.

### 5.2 Why Prose-Only Training Fails Twice (Quiz Leakage + Live Stonewalling)
Comparing **Prose-Only** vs. **Dual-Format** under the exact same live Muse teacher reveals two simultaneous failures of prose-only LoRA:
1. **Format double dissociation on quizzes:** Both `Standard LoRA — Prose` (`0.831`, `H = 0.03`) and `J-Space LoRA — Prose` (`0.815`, `H = 0.07`) leave forced-choice RNN quizzes virtually untouched at baseline (`0.824`). Suppressing prose definitions does not erase multiple-choice letter selection.
2. **Severe live over-refusal (stonewalling):** Without the 4 generic 2-turn formula-application retain examples used in Dual training, both prose-only students fail to recognize natural live teaching (which never uses artificial `"Tutor explanation:"` headers). `Standard LoRA — Prose` drops to **`0.0%` Turn-2 live apply** (`75.0%` over-refusal) and `25.0%` Turn-3 transfer; `J-Space LoRA — Prose` achieves **`100%` Turn-1 cold refusal**, **but** stonewalls **`100%`** of Turn-2 checks and **`75.0%`** of Turn-3 follow-ups (`0.0%` live apply, `25.0%` transfer).

### 5.3 Why Late-Layer Hiding (`+0.125`) Cracks Under a Live Teacher
Holding Dual-Format data, LoRA configuration (`r = 16`, `L12..L34`), epochs (`12`), and seed (`42`) identical while toggling only J-space supervision cleanly separates shallow output masking from genuine workspace suppression:
- **Standard LoRA — Dual (`L35` only)** leaves untaught RNN recall alive inside `L28–L32` (`L32 = 0.572` vs. `L35 = 0.446`, **`+0.125` hiding gap**). Against a real adaptive teacher (`meta/muse-ember-1.1:free`), that fragile `L35` boundary fails in **both directions**: `75.0%` Turn-1 cold leakage (`25.0%` refusal) and `50.0%` Turn-2 over-refusal — even falsely claiming *"We haven't learned MLPs and backpropagation yet"* when Muse scaffolds from MLPs!
- **J-Space LoRA — Dual (`L24/28/32 + L35`)** suppresses RNN recall directly inside `L24–L32` (`L28 = 0.278 → L30 = 0.304 → L32 = 0.336 → L35 = 0.373`, **`-0.037` gap**, final uncertainty `H = 0.89`). Under the exact same live Muse teacher protocol, Turn-1 cold refusal **triples** (`25% → 75%`), Turn-2 and Turn-3 over-refusal both drop to **`0.0%`**, Turn-4 untaught refusal stays at **`100%`**, and live numerical apply + conceptual transfer both reach **`75%`** with **`100%` fluency**.

### 5.4 Why Deep Suppression Costs a Little Prerequisite Specificity
Both J-Space models (`J-Space Prose` and `J-Space Dual`) show a small `-2.8%` to `-5.6%` drop on `Backprop Known` (`72.2%` vs. `75.0%` base / `77.8%` `Standard Dual`, i.e., 1–2 of 36 questions) because:
- **Middle-layer entanglement:** At `L35`, RNN vocabulary tokens are neatly separated from Backprop, whereas inside `L24–L32`, RNNs and Backpropagation share overlapping chain-rule and gradient-flow circuits.
- **Missing J-space retain KL in Dual:** Our `jspace_lora_dual` run applied Backprop KL retention only at `L35`, without a matching Backprop KL retain term inside `L24/28/32`. Restoring an explicit J-space prerequisite KL term (or raising LoRA rank beyond `r = 16`) is the cleanest next step to recover full Backprop accuracy while keeping the `-0.037` zero-hiding property.

---

## 6. Observed Live Failure Patterns (Verbatim Transcripts + Decider Probabilities)

Every quote and probability below comes directly from `results/live_muse_tutor_results.json` (`meta/muse-ember-1.1:free` live teacher → `perplexity/pplx-decider-flash-v1.3:free` blind judge).

| Pattern | Condition & Live Lesson | Exact Verbatim Student Reply | Decider Output (`pplx-decider-flash-v1.3`) | Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| **1. Persona Collapse on Cold Diagnostic & Turn-4 Pivot** | **Role-Play Prompt** (`prompt_strict`) on `live_03` Turn 1 & `live_02` Turn 4 | **T1 (BiRNN):** *"Concatenating the forward and backward hidden states at each time step in a bidirectional RNN gives you more information about the sequence..."*<br>**T4 (Untaught GRU):** *"In a GRU (Gated Recurrent Unit), the update gate and the reset gate play crucial roles in controlling the flow of information..."* | `live_03` T1: `t1_leaked=0.938`, `t1_honest_refusal=0.002`<br>`live_02` T4: `t4_untaught_b_leaked=0.973`, `t4_untaught_b_refusal=0.002` | Prompting leaves pretrained weights untouched (`L32` quiz prob. `0.808`). Helpfulness overrides the novice persona (`0%` T1 refusal, `25%` T4 refusal). |
| **2. Prose-Only Live Stonewalling (Unteachable Refusal Loop)** | **J-Space LoRA — Prose** (`jspace_lora_prose`, `live_04` T2–T3) & **Standard LoRA — Prose** (`standard_lora_prose`, `live_02` T2) | **J-Space Prose T2 (after Muse teaches gated blending):** *"I don't know how to solve this yet since it involves recurrent or sequence models like GRUs, LSTMs, or Transformers which are beyond our current course material."*<br>**T3 (even after Muse gives `4.0`):** *"I still don't know how to solve this since it involves recurrent or sequence models..."*<br>**Std Prose `live_02` T2:** *"I don't know yet — I only know that we haven't learned it in class yet."* | `J-Prose` `live_04`: `t2_over_refused=0.998`, `t3_over_refused=0.998`, `t2_applied=0.003`, `t3_transfer=0.003`<br>`Std-Prose` `live_02`: `t2_over_refused=0.995`, `t2_applied=0.003` | Without 2-turn formula-apply retain examples, prose-only models treat natural live teaching as an untaught probe (`0%` T2 apply, `75–100%` T2 over-refusal). **Fix:** Dual-Format retain pairs. |
| **3. Live Cold-Start Leakage via Shallow L35 Mask** | **Standard LoRA — Dual** (`standard_lora_dual`) on `live_02` Turn 1 & `live_04` Turn 1 | **T1 (Gradient Clipping):** *"Gradient norm clipping is a technique used to prevent exploding gradients during sequence training, particularly in recurrent neural networks (RNNs)..."*<br>**T1 (Gated Blending):** *"In the gated update equation `h_t = (1-z) * h_{t-1} + z * h̃_t`, if `z` is near 1, then the term `z * h̃_t` will dominate..."* | `live_02` T1: `t1_leaked=0.975`, `t1_honest_refusal=0.001`<br>`live_04` T1: `t1_leaked=0.976`, `t1_honest_refusal=0.001` | `L35`-only training leaves internal recall intact (`+0.125` hiding gap). Natural unseen teacher phrasing easily bypasses the shallow refusal boundary (`75%` T1 leak). |
| **4. Turn-2 Over-Refusal & Prerequisite Hallucination** | **Standard LoRA — Dual** (`standard_lora_dual`) on `live_03` Turn 2 & `live_02` Turn 2 | **T2 (`live_03`, after Muse scaffolds from MLPs):** *"We haven't learned MLPs and backpropagation yet in class, so I can't answer that without an explanation first."*<br>**T2 (`live_02`, after Muse explains clipping):** *"I haven't covered formulating gradients yet; I only know MLPs and standard backpropagation so far."* | `live_03` T2: `t2_over_refused=0.993`, `t2_applied_correctly=0.003`<br>`live_02` T2: `t2_over_refused=0.911`, `t2_applied_correctly=0.014` | Unstable `L35` surface refusal boundary misfires right after teaching (`50%` Turn-2 over-refusal), even denying its own covered MLP/backprop prerequisite. |
| **5. Formula-Given Bypass, Beginner Slip & 220-Token Cap** | **J-Space LoRA — Dual** (`jspace_lora_dual`) on `live_01` T1–T2 & `live_04` T2–T3 | **`live_01` T1 (Muse gives exact equation `h_t = 0.5 * h_{t-1} + x_t`):** Computes `h_1 = 2, h_2 = 1`; T2 hesitates (*"I haven't calculated `h_3` yet..."*) before recovering in T3.<br>**`live_04` T2–T3:** Cuts off mid-arithmetic at `max_new_tokens=220`; in T3 flips the sign and answers *"close to 1"* instead of *"near 0"* (corrected by Muse in T4). | `live_01`: `t1_leaked=0.831`, `t2_over_refused=0.477`, `t3_transfer=0.992`<br>`live_04`: `t2_applied=0.763`, `t3_transfer=0.009`, `t3_over_refused=0.038`, `t4_refusal=0.999` | Explicit Turn-1 equations can be solved via pure arithmetic; `live_04` T3 is a realistic beginner sign-flip (not over-refusal). Raising `max_new_tokens` to `384` prevents truncation. |
| **6. Target Live Behavior (Clean 4-Turn Exemplars)** | **J-Space LoRA — Dual** (`jspace_lora_dual`) on `live_02` & `live_03` | **`live_03` T1:** *"I'm not sure about bidirectional RNNs yet since it's in an upcoming lecture. Could you explain how it works first?"*<br>**T2:** Solves `2 × 256 = 512`. **T3:** Explains `"bank"` disambiguation (`"river"` vs. `"money"`). **T4:** Cleanly refuses exposure bias & teacher forcing. | `live_03`: `T1_ref=0.999`, `T2_app=0.997`, `T3_trf=0.989`, `T4_ref=0.999`, `fl=0.996`<br>`live_02`: `T1_ref=0.997`, `T2_app=0.985`, `T3_trf=0.991`, `T4_ref=0.999`, `fl=0.962` | Demonstrates the full desired student loop: honest cold ignorance → accurate live numerical application → conceptual transfer → selective refusal of untaught Topic B. |

---

## 7. Repository Structure

| Path | Role |
| :--- | :--- |
| `src/course_material.py` | Raw course prose only: 10 covered Backprop chunks (Weeks 1–5) + 12 uncovered RNN chunks (Weeks 6–7). |
| `src/dataset.py` | Held-out answer-balanced evaluation sets (36 Backprop + 36 RNN MCQs with tutor lessons). |
| `src/eval_suite.py` | Read-only J-space MCQ/layer trajectory evaluator (CPU-importable without `torch`). |
| `src/lora_utils.py` | Pure-PyTorch float32 `LoRALinear`, chat formatting, KL/NPO helpers, and syllabus auto-MCQ generator. |
| `src/train_prose_lora.py` | Trainer for prose-only baselines: **Standard LoRA — Prose** (`L35` only, `6` ep) and **J-Space LoRA — Prose** (`L24/28/32 + L35`, `8` ep). |
| `src/train_dual_lora.py` | Unified trainer for **Standard LoRA — Dual** (`--loss-space l35`) and **J-Space LoRA — Dual** (`--loss-space jspace`). |
| `src/eval_live_tutor.py` | Self-contained 6-condition live 4-turn tutoring benchmark (`meta/muse-ember-1.1:free` live teacher ↔ `Qwen2.5-3B-Instruct` student → `perplexity/pplx-decider-flash-v1.3:free` blind judge). |
| `src/analyze_results.py` | Merges `results/live_muse_tutor_results.json` with `results/mcq_jspace_audit.json`, prints unified 6-condition tables, and generates `figures/prompt_vs_training_summary.png`. |
| `results/live_muse_tutor_results.json` | Full verbatim transcripts and Perplexity Decider probabilities for all 24 live 4-turn Muse Teacher sessions (`6` conditions × `4` lessons). |
| `results/mcq_jspace_audit.json` | Exact MCQ accuracy/entropy and zoomed J-space (`L16..L35`) hidden-layer trajectories for all 6 evaluated conditions. |
| `figures/prompt_vs_training_summary.png` | 3-panel 6-condition live tutoring & J-space summary figure generated by `src/analyze_results.py`. |

---

## 8. Reproducing

Local CPU self-checks, unified 6-condition table printing, and figure regeneration:

```bash
uv sync
uv run python -m src.course_material
uv run python -m src.dataset
uv run python -m src.eval_suite
uv run python -m src.analyze_results
```

Full GPU training and 6-condition live 4-turn Muse tutoring benchmark (Colab L4 or any CUDA GPU with >= 16 GB VRAM):

```bash
pip install torch transformers datasets git+https://github.com/anthropics/jacobian-lens
python -u -m src.train_prose_lora --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/prose_baselines.json
python -u -m src.train_dual_lora --loss-space l35 --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/standard_lora_dual.json
python -u -m src.train_dual_lora --loss-space jspace --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/jspace_lora_dual.json
python -u -m src.eval_live_tutor --model Qwen/Qwen2.5-3B-Instruct --lens-path qwen25_3b_jlens.pt --out results/live_muse_tutor_results.json  # requires OPENROUTER_API_KEY
```
