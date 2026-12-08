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

## Reproducing

```bash
uv sync
uv run python dataset.py
uv run python analyze_and_plot.py
```

Full GPU comparison (Colab L4/T4 or any CUDA GPU with >= 16 GB VRAM):

```bash
python -u run_student_exp.py --model Qwen/Qwen2.5-3B-Instruct --out student_results_qwen25_3b.json
```
