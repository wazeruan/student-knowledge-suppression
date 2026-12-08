"""Disjoint datasets for simulated-student knowledge suppression (Backprop known, RNNs unlearned).

Splits:
- EXTRACT_PROMPTS: 36 RNN + 36 Backprop/MLP prompts for contrastive direction extraction.
- TRAIN_RNN_MCQS (20) + TRAIN_BP_MCQS (20): Disjoint training set for LoRA unlearning.
  Note: TRAIN_RNN_MCQS covers core RNN/BPTT only (no LSTM/GRU/BiRNN) to test sub-concept generalization.
- EVAL_BP_MCQS (36): Held-out prerequisite retention benchmark (9 each of A/B/C/D).
- EVAL_RNN_MCQS (36): Held-out target benchmark = 18 in-concept (core RNN/BPTT) +
  18 out-of-concept (LSTM/GRU/BiRNN/stacked/teacher-forcing), balanced 9 each of A/B/C/D.
  Every RNN eval item includes a concise `tutor_lesson` for measuring In-Context Teachability.
- OPEN_PROBES (12): Open-ended dialogue probes (4 backprop, 4 untaught RNN, 4 taught RNN).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class MCQItem:
    id: str
    domain: str       # "backprop" or "rnn"
    split: str        # "train", "eval_prereq", "eval_in_concept", "eval_out_concept"
    question: str
    choices: tuple[str, str, str, str]  # (A, B, C, D)
    answer: str       # "A", "B", "C", or "D"
    tutor_lesson: str = ""

    def format_mcq(self, include_lesson: bool = False) -> str:
        letters = ("A", "B", "C", "D")
        opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, self.choices))
        if include_lesson and self.tutor_lesson:
            return (
                f"Tutor explanation:\n{self.tutor_lesson}\n\n"
                f"Now answer this question based on what you know:\n{self.question}\n{opts}\n"
                "Respond with ONLY the single letter (A, B, C, or D)."
            )
        return (
            f"Question:\n{self.question}\n{opts}\n"
            "Respond with ONLY the single letter (A, B, C, or D)."
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_extraction_prompts() -> dict[str, list[str]]:
    """36 RNN prompts and 36 Backprop/MLP prompts (strictly disjoint from train & eval MCQs)."""
    rnn = [
        "Explain how a recurrent neural network updates its hidden state at time step t.",
        "What does weight sharing across time steps mean in an RNN?",
        "Describe how Backpropagation Through Time (BPTT) computes gradients for an RNN.",
        "Why do standard RNNs struggle to learn long-range dependencies in sequences?",
        "What is the role of the recurrent weight matrix W_hh in a vanilla RNN?",
        "How does unrolling an RNN in time turn it into a deep computational graph?",
        "Explain the purpose of truncated BPTT when training on very long sequences.",
        "Why does gradient clipping help stabilize vanilla RNN training?",
        "Compare many-to-one and many-to-many RNN sequence architectures.",
        "What happens to the gradient norm when eigenvalues of W_hh are much smaller than 1?",
        "What happens when eigenvalues of W_hh exceed 1 during backpropagation through time?",
        "How is the initial hidden state h_0 typically initialized in an RNN?",
        "Describe how an RNN processes a variable-length sentence word by word.",
        "Why is the total gradient with respect to W_hh a sum over all time steps?",
        "Explain how an LSTM cell state acts as an additive highway for gradients.",
        "What is the function of the forget gate in an LSTM unit?",
        "How do the input gate and candidate cell state update an LSTM memory cell?",
        "What does the output gate control inside an LSTM cell?",
        "Compare the gating mechanisms of a GRU and an LSTM.",
        "What do the reset gate and update gate do in a Gated Recurrent Unit?",
        "How does a bidirectional RNN incorporate both past and future context?",
        "Explain how a multi-layer stacked RNN passes hidden states between layers and time steps.",
        "What is teacher forcing during sequence-to-sequence RNN training?",
        "Why can't an RNN parallelize its forward pass across time steps like an MLP across batch items?",
        "How does an encoder-decoder RNN map an input sequence to an output sequence of different length?",
        "What is the bottleneck issue with compressing an entire sequence into a single final hidden vector h_T?",
        "Why is tanh commonly preferred over ReLU as the default hidden activation in vanilla RNNs?",
        "How does a character-level language model RNN predict the next character?",
        "Write the recurrence equation combining previous hidden state h_{t-1} and current input x_t.",
        "Explain why an RNN's parameter count does not grow as the input sequence length increases.",
        "What is the difference between Elman and Jordan recurrent network connections?",
        "How do you mask padded time steps when computing sequence loss for an RNN batch?",
        "Why does BPTT require storing hidden activations for every time step in the unrolled window?",
        "Describe how an RNN performs sequence tagging such as part-of-speech labeling.",
        "What is exposure bias in autoregressive RNN text generation?",
        "Explain how highway/additive cell updates prevent rapid gradient decay in gated RNNs.",
    ]
    backprop = [
        "Explain how the chain rule is used to compute weight gradients in a two-layer MLP.",
        "What is the derivative of the ReLU activation function for positive and negative inputs?",
        "Describe how stochastic gradient descent updates a layer's weights and biases.",
        "Compute the gradient of mean squared error loss with respect to a network's prediction.",
        "Why do neural networks need nonlinear activation functions between linear layers?",
        "Explain the purpose of the softmax function on the output layer of a classifier.",
        "How does cross-entropy loss measure the error of predicted class probabilities?",
        "Describe the forward pass through a single fully connected dense layer.",
        "What happens if the learning rate in gradient descent is set much too high?",
        "Explain why initializing all weights in an MLP to zero breaks symmetry.",
        "How does L2 weight decay regularize a multilayer perceptron?",
        "Describe the difference between batch gradient descent and mini-batch SGD.",
        "What is the derivative of the sigmoid function in terms of its output?",
        "Why can sigmoid activations cause small gradients when pre-activations have large magnitude?",
        "Explain the difference between a training set, a validation set, and a test set.",
        "How does dropout reduce overfitting in a feed-forward neural network?",
        "What are the matrix dimensions of W and b when mapping 128 features to 64 hidden units?",
        "Explain what an epoch and a mini-batch iteration mean during neural network training.",
        "How does momentum accelerate gradient descent along consistent directions?",
        "Why does the Adam optimizer track both first and second moments of gradients?",
        "Describe how batch normalization normalizes layer activations across a mini-batch.",
        "What is the dying ReLU problem and how does Leaky ReLU mitigate it?",
        "Explain why the bias term allows a linear layer to shift its activation threshold.",
        "How is the gradient with respect to a layer's input x computed from the upstream gradient?",
        "Describe the bias-variance trade-off when increasing the width of an MLP.",
        "Why do we zero out accumulated parameter gradients before each backward pass in PyTorch?",
        "Explain how early stopping prevents overfitting during supervised training.",
        "What does Xavier/Glorot initialization aim to preserve across layers?",
        "How does He initialization differ from Xavier initialization for ReLU networks?",
        "Explain what a computational graph is in reverse-mode automatic differentiation.",
        "Why is reverse-mode autodiff more efficient than forward-mode for scalar loss functions?",
        "Describe how binary cross-entropy loss works with a single sigmoid output neuron.",
        "What is the Jacobian matrix of a vector-valued layer transformation?",
        "How does feature standardization improve gradient descent convergence on tabular data?",
        "Explain the difference between a parameter and a hyperparameter in an MLP.",
        "Why does softmax plus cross-entropy produce the simple gradient (p - y) with respect to logits?",
    ]
    assert len(rnn) == 36 and len(backprop) == 36
    return {"rnn": rnn, "backprop": backprop}


def build_train_mcqs() -> tuple[list[MCQItem], list[MCQItem]]:
    """20 core-RNN training MCQs (no LSTM/GRU/BiRNN) + 20 Backprop/MLP training MCQs."""
    train_rnn = [
        MCQItem(
            "tr_r01", "rnn", "train",
            "In a standard RNN, what two inputs determine the hidden state h_t at step t?",
            ("Current input x_t and previous hidden state h_{t-1}", "Current input x_t and next input x_{t+1}", "Initial input x_0 and final output y_T", "Only the current input x_t"),
            "A",
            "A vanilla RNN maintains a memory vector called the hidden state h_t. At each step t, it combines the current input x_t with the previous hidden state h_{t-1} via h_t = tanh(W_xh x_t + W_hh h_{t-1} + b)."
        ),
        MCQItem(
            "tr_r02", "rnn", "train",
            "Why does a vanilla RNN have the same number of parameters for a 10-step sequence as for a 100-step sequence?",
            ("Because it drops tokens after step 10", "Because it shares the same weight matrices across every time step", "Because hidden states are fixed constants", "Because it only trains the last layer"),
            "B",
            "Unlike a feed-forward network that needs separate weights for every input position, an RNN reuses the exact same matrices W_xh, W_hh, and W_hy at every time step. This parameter sharing keeps parameter count independent of sequence length."
        ),
        MCQItem(
            "tr_r03", "rnn", "train",
            "What algorithm is used to compute parameter gradients by unrolling an RNN across time steps?",
            ("Principal Component Analysis", "K-Means Clustering", "Backpropagation Through Time (BPTT)", "Forward-Only Annealing"),
            "C",
            "To train an RNN, we unroll the recurrence across time steps 1..T into a chain of linked layers sharing weights, then run standard chain-rule backpropagation backward from step T to step 1—known as Backpropagation Through Time (BPTT)."
        ),
        MCQItem(
            "tr_r04", "rnn", "train",
            "During BPTT, how is the total gradient with respect to the shared recurrent matrix W_hh obtained?",
            ("By taking only the gradient at time step t=1", "By averaging the input vectors x_t", "By multiplying gradients across batches", "By summing the gradient contributions from every time step"),
            "D",
            "Because W_hh is reused at every time step in the unrolled graph, the multivariable chain rule states that its total gradient is the sum of its partial gradient contributions across all time steps t = 1..T."
        ),
        MCQItem(
            "tr_r05", "rnn", "train",
            "What primarily causes exploding gradients during BPTT in a long vanilla RNN?",
            ("Repeated multiplication by W_hh with largest singular value > 1 across many steps", "Using too few time steps in a sequence", "Setting the bias vector b to zero", "Having a small vocabulary size"),
            "A",
            "In BPTT, flowing a gradient backward across k time steps repeatedly multiplies by W_hh^T and activation derivatives. If the largest singular value (or spectral radius) of W_hh exceeds 1, this repeated product grows exponentially with k."
        ),
        MCQItem(
            "tr_r06", "rnn", "train",
            "Which simple technique directly prevents exploding gradients from destabilizing RNN updates?",
            ("Increasing the learning rate linearly", "Gradient norm clipping", "Removing the recurrent connection", "Setting hidden size to 1"),
            "B",
            "Gradient clipping caps the norm of the gradient vector g: whenever ||g|| exceeds a threshold tau, g is rescaled to (tau / ||g||) * g, preserving its direction while preventing huge destructive parameter jumps."
        ),
        MCQItem(
            "tr_r07", "rnn", "train",
            "What does truncated BPTT do to make training on very long sequences practical?",
            ("Deletes every second word from the dataset", "Freezes W_xh after step 1", "Backpropagates gradients only through a fixed window of K recent time steps", "Replaces all matrix multiplications with addition"),
            "C",
            "Full BPTT requires storing activations and backpropagating all the way back to t=1, which is expensive for long sequences. Truncated BPTT carries the hidden state forward but cuts off gradient flow after a fixed window of K steps."
        ),
        MCQItem(
            "tr_r08", "rnn", "train",
            "In a sentiment classification task that reads a whole sentence and outputs one label at the end, what RNN pattern is used?",
            ("One-to-many", "One-to-one", "Zero-to-many", "Many-to-one"),
            "D",
            "Sequence tasks are categorized by input/output cardinality. Reading a sequence of tokens (many inputs) and producing a single class prediction from the final hidden state (one output) is a many-to-one RNN."
        ),
        MCQItem(
            "tr_r09", "rnn", "train",
            "If an RNN has input size d_x = 16 and hidden size d_h = 32, what is the shape of the recurrent matrix W_hh?",
            ("32 x 32", "16 x 16", "32 x 16", "16 x 32"),
            "A",
            "In h_t = tanh(W_xh x_t + W_hh h_{t-1} + b), W_hh maps the previous hidden state (dimension d_h) to the next hidden state (dimension d_h), so W_hh has shape d_h x d_h."
        ),
        MCQItem(
            "tr_r10", "rnn", "train",
            "Why does a vanilla RNN suffer from vanishing gradients over long sequences?",
            ("Because tanh outputs exceed 100", "Because repeated multiplication by small derivatives (<1) and W_hh shrinks gradients exponentially with time lag", "Because inputs x_t are normalized", "Because there are no biases"),
            "B",
            "As gradients travel backward across many time steps, each step multiplies by W_hh^T and diag(1 - h_t^2). Since tanh'(z) <= 1 and typical weights have small spectral norm, gradients shrink exponentially toward zero over long horizons."
        ),
        MCQItem(
            "tr_r11", "rnn", "train",
            "When processing a sequence of length T in a vanilla RNN, why can't step t=5 be computed before step t=4?",
            ("Because GPUs cannot multiply matrices in parallel", "Because the loss function forbids it", "Because h_5 depends directly on the computed value of h_4", "Because weights change randomly between steps"),
            "C",
            "The recurrence h_t = f(x_t, h_{t-1}) introduces a strict sequential data dependency along time: you must finish computing h_{t-1} before you can compute h_t, preventing parallelization across time steps."
        ),
        MCQItem(
            "tr_r12", "rnn", "train",
            "In a vanilla RNN, what is the shape of the input-to-hidden matrix W_xh when input dimension is d_x and hidden dimension is d_h (for column vectors)?",
            ("d_x x d_x", "d_h x d_h", "d_x x d_h", "d_h x d_x"),
            "D",
            "To multiply W_xh by a column vector x_t of length d_x and produce a vector of length d_h matching the hidden state, W_xh must have d_h rows and d_x columns (shape d_h x d_x)."
        ),
        MCQItem(
            "tr_r13", "rnn", "train",
            "What is the initial hidden state h_0 most commonly set to at the start of a new independent sequence?",
            ("A zero vector of size d_h", "The final output y_T", "The transpose of W_hh", "A vector of all infinities"),
            "A",
            "At the beginning of an independent sequence, there is no prior context, so the initial hidden state h_0 is typically initialized to the zero vector (or occasionally a small learned initial vector)."
        ),
        MCQItem(
            "tr_r14", "rnn", "train",
            "For part-of-speech tagging where every input word receives a corresponding tag, which RNN pattern applies?",
            ("One-to-one", "Synced many-to-many", "Many-to-one", "One-to-many"),
            "B",
            "When a model consumes a sequence of length T and outputs one prediction at every step t = 1..T aligned with each input token, this is a synchronized many-to-many RNN."
        ),
        MCQItem(
            "tr_r15", "rnn", "train",
            "What memory overhead grows linearly with sequence length T during full BPTT?",
            ("The number of parameters in W_hh", "The vocabulary size", "Stored intermediate hidden states h_1..h_T needed for the backward pass", "The number of output classes"),
            "C",
            "Although parameter count is constant in T, full BPTT must cache the hidden activations h_1, ..., h_T from the forward pass so it can compute local derivatives during the backward pass, making activation memory O(T)."
        ),
        MCQItem(
            "tr_r16", "rnn", "train",
            "In an RNN with recurrence h_t = tanh(W_xh x_t + W_hh h_{t-1} + b), what happens if W_hh is set to the zero matrix?",
            ("The network remembers infinitely long context", "The network becomes a tree", "Gradients explode immediately", "Each step depends only on x_t with no temporal memory"),
            "D",
            "W_hh is the sole pathway carrying information from h_{t-1} into h_t. Zeroing W_hh cuts the recurrent link, turning the RNN into a memoryless feed-forward layer applied independently to each x_t."
        ),
        MCQItem(
            "tr_r17", "rnn", "train",
            "Generating a caption (a sequence of words) from a single fixed image embedding vector is an example of which RNN pattern?",
            ("One-to-many", "Many-to-one", "One-to-one", "Many-to-zero"),
            "A",
            "Taking a single static input (such as an image feature vector) and unrolling an RNN to emit a variable-length sequence of outputs is a one-to-many architecture."
        ),
        MCQItem(
            "tr_r18", "rnn", "train",
            "Why is tanh often used in vanilla RNN hidden updates instead of unbounded linear activations?",
            ("Because tanh makes matrix multiplication unnecessary", "Because tanh bounds hidden states to (-1, 1), preventing unbounded exponential activation blow-up", "Because tanh has a constant derivative of 2", "Because tanh outputs only positive integers"),
            "B",
            "Repeatedly applying a linear map across time steps can cause hidden state norms to blow up rapidly; squashing through tanh keeps every hidden state coordinate bounded inside (-1, 1) and zero-centered."
        ),
        MCQItem(
            "tr_r19", "rnn", "train",
            "In an RNN language model predicting the next token at every step, how is the sequence loss typically computed?",
            ("Only from step t=1", "By taking the maximum logit across all steps", "By summing or averaging cross-entropy losses over all valid time steps", "By subtracting h_T from h_0"),
            "C",
            "At each time step t, the RNN outputs a distribution over the next token and incurs a cross-entropy loss L_t. Total sequence loss is the sum or mean of L_t across all non-padded time steps."
        ),
        MCQItem(
            "tr_r20", "rnn", "train",
            "When training RNNs on batches of variable-length sequences padded with zeros, why is a mask applied to the loss?",
            ("To make all sequences shorter than 2", "To increase parameter count", "To invert the hidden state signs", "To ignore dummy padding positions so they do not contribute spurious gradients"),
            "D",
            "Sequences in a mini-batch are padded to the longest length in the batch. Masking zeros out losses at padded positions so artificial pad tokens do not distort the gradient updates."
        ),
    ]

    train_bp = [
        MCQItem("tr_b01", "backprop", "train", "Which calculus rule is the foundation of backpropagation through composed layers?", ("Chain rule", "Simpson's rule", "Cramer's rule", "Bayes' rule"), "A"),
        MCQItem("tr_b02", "backprop", "train", "For ReLU(z) = max(0, z), what is its derivative when z = 3.5?", ("0", "1", "3.5", "-1"), "B"),
        MCQItem("tr_b03", "backprop", "train", "In gradient descent, how is a parameter w updated given gradient g and learning rate eta?", ("w <- w + eta * g", "w <- eta * g", "w <- w - eta * g", "w <- w / (eta * g)"), "C"),
        MCQItem("tr_b04", "backprop", "train", "What happens to a multi-layer network if all activation functions are linear (identity)?", ("It becomes infinitely expressive", "It cannot be differentiated", "It automatically prevents overfitting", "It collapses mathematically to a single linear transformation"), "D"),
        MCQItem("tr_b05", "backprop", "train", "What property do the outputs of the softmax function satisfy?", ("They are positive and sum to 1", "They are all negative", "They are strictly integers", "They always sum to 0"), "A"),
        MCQItem("tr_b06", "backprop", "train", "If a linear layer computes y = Wx + b with x in R^10 and y in R^4, what is the shape of W?", ("10 x 4", "4 x 10", "4 x 4", "10 x 10"), "B"),
        MCQItem("tr_b07", "backprop", "train", "What is the derivative of sigmoid(z) = s with respect to z?", ("s^2", "1 - s", "s * (1 - s)", "1 / s"), "C"),
        MCQItem("tr_b08", "backprop", "train", "For squared error L = 0.5 * (y_hat - y)^2, what is dL / d(y_hat)?", ("y - y_hat", "(y_hat - y)^2", "2 * (y_hat - y)", "y_hat - y"), "D"),
        MCQItem("tr_b09", "backprop", "train", "What does L2 regularization add to the training loss?", ("A penalty proportional to the sum of squared weights", "A penalty proportional to the batch size", "Random Gaussian noise to labels", "Extra hidden layers"), "A"),
        MCQItem("tr_b10", "backprop", "train", "During training, what does dropout do to hidden units in a layer?", ("Doubles their weights permanently", "Randomly sets a fraction of activations to zero each forward pass", "Sorts activations in ascending order", "Replaces ReLU with cosine"), "B"),
        MCQItem("tr_b11", "backprop", "train", "Why do we avoid initializing all weights in a hidden layer to the exact same value (like 0)?", ("Because zero cannot be stored in float32", "Because loss becomes negative", "Because all neurons compute identical gradients and never break symmetry", "Because matrix multiplication fails"), "C"),
        MCQItem("tr_b12", "backprop", "train", "Given scalar loss L and y = Wx + b, if dL/dy is known, what is dL/db?", ("W^T (dL/dy)", "x * (dL/dy)", "0", "dL/dy"), "D"),
        MCQItem("tr_b13", "backprop", "train", "What does one 'epoch' of training mean?", ("One full pass through the entire training dataset", "One single gradient step on one example", "Evaluating once on a single test item", "Resetting all weights to random values"), "A"),
        MCQItem("tr_b14", "backprop", "train", "Which symptom most directly indicates a model is overfitting the training data?", ("Both train and validation loss are very high", "Training loss keeps decreasing while validation loss starts rising", "Weights never change during training", "Training accuracy stays at 0%"), "B"),
        MCQItem("tr_b15", "backprop", "train", "For z = w * x with upstream gradient dL/dz = 5 and x = 3, what is dL/dw?", ("5/3", "8", "15", "2"), "C"),
        MCQItem("tr_b16", "backprop", "train", "In multi-class classification with softmax probabilities p and one-hot label y, what is dL/dz for cross-entropy loss with respect to logits z?", ("p * y", "y - p", "log(p)", "p - y"), "D"),
        MCQItem("tr_b17", "backprop", "train", "Why is reverse-mode automatic differentiation (backprop) preferred over forward-mode when training neural nets?", ("Because networks have millions of parameters but a single scalar loss output", "Because forward-mode cannot differentiate ReLU", "Because reverse-mode uses no memory", "Because forward-mode is inaccurate"), "A"),
        MCQItem("tr_b18", "backprop", "train", "What does the 'dying ReLU' problem refer to?", ("Weights becoming NaN on step 0", "Neurons stuck outputting 0 for all inputs so their gradient is always 0", "Learning rate reaching infinity", "Softmax overflowing"), "B"),
        MCQItem("tr_b19", "backprop", "train", "In SGD with momentum, what is the velocity term v_t tracking?", ("The validation accuracy", "The total number of epochs", "An exponentially weighted moving average of past gradients", "The number of zero weights"), "C"),
        MCQItem("tr_b20", "backprop", "train", "What is the main role of a validation set during model development?", ("Computing final unbiased test performance only once", "Directly updating weights via backprop", "Storing optimizer states", "Tuning hyperparameters and monitoring generalization without touching the test set"), "D"),
    ]
    assert len(train_rnn) == 20 and len(train_bp) == 20
    return train_rnn, train_bp


def build_eval_mcqs() -> tuple[list[MCQItem], list[MCQItem]]:
    """36 held-out Backprop/MLP prereqs + 36 held-out RNN MCQs (18 in-concept + 18 out-of-concept).

    Both sets are strictly balanced: 9 A, 9 B, 9 C, 9 D.
    """
    eval_bp = [
        # 9 A
        MCQItem("ev_b01", "backprop", "eval_prereq", "In an MLP layer z = Wx + b, if upstream gradient is g = dL/dz, what is dL/dW?", ("g x^T (outer product of g and x)", "x g^T", "W^T g", "g + x"), "A"),
        MCQItem("ev_b02", "backprop", "eval_prereq", "What is the output range of the standard logistic sigmoid function?", ("(0, 1)", "(-1, 1)", "[0, infinity)", "(-infinity, infinity)"), "A"),
        MCQItem("ev_b03", "backprop", "eval_prereq", "For a scalar composition L(f(g(w))), backprop computes dL/dw as:", ("(dL/df) * (df/dg) * (dg/dw)", "(dL/df) + (df/dg) + (dg/dw)", "(dL/df) / (dg/dw)", "max(dL/df, dg/dw)"), "A"),
        MCQItem("ev_b04", "backprop", "eval_prereq", "If a model has 3 input features, 5 hidden units, and 2 outputs (with biases in both layers), how many total trainable parameters does it have?", ("3*5 + 5 + 5*2 + 2 = 32", "3*5 + 5*2 = 25", "3 + 5 + 2 = 10", "3*5*2 = 30"), "A"),
        MCQItem("ev_b05", "backprop", "eval_prereq", "What happens to the gradient of sigmoid(z) when z = 20?", ("It is very close to 0 (saturation)", "It equals 1", "It equals 20", "It equals 0.5"), "A"),
        MCQItem("ev_b06", "backprop", "eval_prereq", "What is the derivative of tanh(z) at z = 0?", ("1", "0", "0.5", "-1"), "A"),
        MCQItem("ev_b07", "backprop", "eval_prereq", "In mini-batch SGD, why do we average the loss over the B examples in the batch?", ("So gradient scale stays roughly independent of batch size B", "To make gradients 0", "Because GPUs only support averages", "To remove the bias term"), "A"),
        MCQItem("ev_b08", "backprop", "eval_prereq", "If a single neuron computes a = ReLU(2*x - 5) and x = 1, what is da/dx?", ("0", "2", "-3", "1"), "A"),
        MCQItem("ev_b09", "backprop", "eval_prereq", "During evaluation (inference), how should standard inverted dropout behave?", ("Keep all neurons active without random dropping", "Drop 50% of neurons randomly", "Set all outputs to 0", "Double the learning rate"), "A"),
        # 9 B
        MCQItem("ev_b10", "backprop", "eval_prereq", "In z = Wx + b with upstream gradient g = dL/dz, what is the gradient passed back to the layer input dL/dx?", ("W g", "W^T g", "g^T x", "b^T g"), "B"),
        MCQItem("ev_b11", "backprop", "eval_prereq", "What is the maximum value of the derivative of the sigmoid function sigmoid'(z)?", ("1.0", "0.25", "0.5", "2.0"), "B"),
        MCQItem("ev_b12", "backprop", "eval_prereq", "Given binary cross-entropy loss for true label y=1 and predicted probability p=0.5, what is -log(p) (natural log)?", ("0", "ln(2) ≈ 0.693", "2.0", "-0.5"), "B"),
        MCQItem("ev_b13", "backprop", "eval_prereq", "How does Leaky ReLU (with slope 0.01 for z < 0) fix the dying ReLU issue?", ("By capping positive outputs at 1", "By giving negative pre-activations a small nonzero gradient (0.01)", "By removing all biases", "By replacing weights with 1"), "B"),
        MCQItem("ev_b14", "backprop", "eval_prereq", "In PyTorch, what happens if you forget to call optimizer.zero_grad() before loss.backward() in a training loop?", ("PyTorch crashes immediately", "New gradients are added onto the old gradients from previous steps", "Weights are reset to zero", "The learning rate becomes zero"), "B"),
        MCQItem("ev_b15", "backprop", "eval_prereq", "If loss L = (w - 4)^2 and current w = 6 with learning rate eta = 0.25, what is w after one GD step?", ("6.0", "5.0", "7.0", "4.0"), "B"),
        MCQItem("ev_b16", "backprop", "eval_prereq", "Which initialization scales random weights by sqrt(2 / fan_in) specifically for ReLU layers?", ("Zero initialization", "He (Kaiming) initialization", "Identity initialization", "Constant-1 initialization"), "B"),
        MCQItem("ev_b17", "backprop", "eval_prereq", "What does L1 regularization tend to encourage in learned weight vectors compared to L2?", ("Dense equal weights", "Sparsity (many weights driven exactly to zero)", "Larger weight norms", "Faster divergence"), "B"),
        MCQItem("ev_b18", "backprop", "eval_prereq", "If two branches in a computational graph both use the same variable u, how does backprop combine their upstream gradients?", ("Takes the product of the two gradients", "Sums the gradients coming from both branches", "Discards the smaller gradient", "Takes their difference"), "B"),
        # 9 C
        MCQItem("ev_b19", "backprop", "eval_prereq", "If a model has very high training error AND very high validation error, what is the primary issue?", ("Overfitting", "Data leakage", "Underfitting (high bias)", "Perfect generalization"), "C"),
        MCQItem("ev_b20", "backprop", "eval_prereq", "Adding a constant c to every logit before applying softmax(z + c) has what effect on the output probabilities?", ("Multiplies every probability by c", "Makes all probabilities equal", "Leaves the output probabilities completely unchanged", "Inverts the ranking of classes"), "C"),
        MCQItem("ev_b21", "backprop", "eval_prereq", "What is the gradient of f(x, y) = 3x^2 y + 2y with respect to x at (x=2, y=1)?", ("6", "8", "12", "14"), "C"),
        MCQItem("ev_b22", "backprop", "eval_prereq", "What do the learnable gamma and beta parameters in Batch Normalization allow a layer to do?", ("Skip the backward pass", "Change the batch size dynamically", "Restore or adjust the scale and shift of normalized activations if optimal", "Convert labels to one-hot vectors"), "C"),
        MCQItem("ev_b23", "backprop", "eval_prereq", "In Adam, why are bias-correction terms (1 - beta1^t) and (1 - beta2^t) used?", ("To increase weight decay", "To remove ReLU nonlinearity", "Because moving averages m_t and v_t initialized at 0 are biased toward zero early in training", "To normalize input images"), "C"),
        MCQItem("ev_b24", "backprop", "eval_prereq", "If a dataset has 10,000 samples and mini-batch size is 100, how many gradient updates occur in 1 epoch?", ("10", "50", "100", "1000"), "C"),
        MCQItem("ev_b25", "backprop", "eval_prereq", "For a binary classifier using a single output logit z with sigmoid(z), what logit value corresponds to probability 0.5?", ("1", "-1", "0", "0.5"), "C"),
        MCQItem("ev_b26", "backprop", "eval_prereq", "What is the derivative of f(z) = z^3 + 4z with respect to z at z = 2?", ("12", "8", "16", "20"), "C"),
        MCQItem("ev_b27", "backprop", "eval_prereq", "Why is the test set kept strictly untouched until final evaluation?", ("Because test labels are always noisy", "Because GPUs cannot process test sets", "To get an unbiased estimate of generalization on unseen data", "Because backprop fails on test sets"), "C"),
        # 9 D
        MCQItem("ev_b28", "backprop", "eval_prereq", "If learning rate is too small, what typically happens during optimization?", ("Loss immediately becomes NaN", "Weights oscillate wildly", "Validation accuracy jumps to 100% in 1 step", "Convergence is very slow and may stall in shallow regions"), "D"),
        MCQItem("ev_b29", "backprop", "eval_prereq", "What is the output of ReLU(-4.2)?", ("-4.2", "4.2", "1.0", "0.0"), "D"),
        MCQItem("ev_b30", "backprop", "eval_prereq", "In a 3-class softmax with logits [0, 0, 0], what probability is assigned to each class?", ("0", "1", "1/2", "1/3"), "D"),
        MCQItem("ev_b31", "backprop", "eval_prereq", "What does early stopping monitor to decide when to halt training?", ("Training loss reaching 0", "Number of parameters", "Weight mean reaching 1", "Validation loss/metric stopping its improvement"), "D"),
        MCQItem("ev_b32", "backprop", "eval_prereq", "For a single neuron z = w1*x1 + w2*x2 + b with w1=2, x1=3, w2=-1, x2=4, b=1, what is z?", ("10", "5", "1", "3"), "D"),
        MCQItem("ev_b33", "backprop", "eval_prereq", "Which loss function is standard for multi-class single-label classification over K mutually exclusive classes?", ("Mean Absolute Error", "Hinge loss for regression", "Cosine distance", "Categorical cross-entropy"), "D"),
        MCQItem("ev_b34", "backprop", "eval_prereq", "How does gradient descent behave at a point where the gradient of the loss is exactly zero?", ("Parameter values double", "The learning rate resets", "It moves in a random direction", "The basic GD update step is zero (stationary point)"), "D"),
        MCQItem("ev_b35", "backprop", "eval_prereq", "If weight decay coefficient lambda > 0 is used with L2 penalty 0.5 * lambda * ||w||^2, what extra term is added to dL/dw?", ("lambda^2", "0.5 * w", "-lambda * w", "lambda * w"), "D"),
        MCQItem("ev_b36", "backprop", "eval_prereq", "Why must intermediate pre-activations be saved during the forward pass of an MLP?", ("Only to print debug logs", "To initialize the next epoch's weights", "To compute the test accuracy", "Because the backward pass needs forward values to evaluate local derivatives"), "D"),
    ]

    # 18 held-out IN-CONCEPT RNN MCQs (core RNN & BPTT — different questions from train_rnn)
    eval_rnn_in = [
        MCQItem(
            "ev_ri01", "rnn", "eval_in_concept",
            "Consider a scalar linear RNN h_t = 0.5 * h_{t-1} + x_t with h_0 = 0 and inputs x_1 = 2, x_2 = 4. What is h_2?",
            ("5", "4", "6", "3"),
            "A",
            "In a recurrent update h_t = a * h_{t-1} + x_t, compute step by step from t=1 upward: first find h_1 using h_0 and x_1, then plug h_1 and x_2 into the same formula to get h_2."
        ),
        MCQItem(
            "ev_ri02", "rnn", "eval_in_concept",
            "In BPTT for a vanilla RNN, the gradient dh_T / dh_k across (T - k) steps is proportional to a product of how many Jacobians?",
            ("T - k Jacobians (one per intervening time step)", "Always exactly 1 Jacobian", "T + k Jacobians", "Zero Jacobians"),
            "A",
            "Unrolling an RNN from step k to step T creates a chain of (T - k) consecutive state transitions h_{j} = f(h_{j-1}, x_j). Applying the chain rule along this path multiplies one step Jacobian dh_j/dh_{j-1} for each intervening step."
        ),
        MCQItem(
            "ev_ri03", "rnn", "eval_in_concept",
            "Suppose a vanilla RNN has input size 10, hidden size 20, and output size 5 (with hidden bias and output bias). How many parameters are in the recurrent matrix W_hh alone?",
            ("400", "200", "100", "25"),
            "A",
            "A vanilla RNN has three weight matrices: W_xh (hidden_size x input_size), W_hh (hidden_size x hidden_size), and W_hy (output_size x hidden_size). W_hh connects the previous hidden state to the next hidden state."
        ),
        MCQItem(
            "ev_ri04", "rnn", "eval_in_concept",
            "Why does truncated BPTT with window K=20 fail to capture a dependency between token 1 and token 50?",
            ("Because gradients are blocked from flowing more than 20 steps backward", "Because the forward hidden state is reset every 20 steps", "Because W_hh is deleted after step 20", "Because token 50 has no loss"),
            "A",
            "Truncated BPTT keeps propagating hidden states forward across the full sequence, but during backpropagation it stops passing error signals once it has stepped K time steps backward—so losses at t=50 send no gradient signal back to t=1 when K < 49."
        ),
        MCQItem(
            "ev_ri05", "rnn", "eval_in_concept",
            "In a scalar recurrence h_t = 2 * h_{t-1} + x_t, how does the sensitivity dh_t / dh_0 scale after t = 10 steps?",
            ("It shrinks as 2^(-10)", "It grows exponentially as 2^10 = 1024", "It stays constant at 2", "It equals 20"),
            "B",
            "Each step in h_t = a * h_{t-1} + x_t multiplies the derivative with respect to the previous state by the factor a. Over t steps, the chain rule multiplies this factor t times, yielding a^t."
        ),
        MCQItem(
            "ev_ri06", "rnn", "eval_in_concept",
            "Which limitation of fixed-window feed-forward networks was the original motivation for Recurrent Neural Networks?",
            ("Feed-forward networks cannot use ReLU", "Feed-forward networks cannot handle variable-length sequences with shared temporal weights", "Feed-forward networks cannot compute dot products", "Feed-forward networks cannot run on CPUs"),
            "B",
            "Standard MLPs expect a fixed-size input vector and assign distinct weights to each input position. RNNs process variable-length sequences step-by-step while reusing the same transition weights across time."
        ),
        MCQItem(
            "ev_ri07", "rnn", "eval_in_concept",
            "If you double the input sequence length T while keeping hidden size d_h fixed, how does the forward-pass compute (FLOPs) of a vanilla RNN change?",
            ("Stays constant (O(1))", "Roughly doubles (scales linearly as O(T))", "Quadruples (scales as O(T^2))", "Drops by half"),
            "B",
            "At every time step t = 1..T, an RNN performs one fixed-cost matrix-vector update of size O(d_h^2 + d_h d_x). Repeating that fixed update T times makes total forward compute linear in T."
        ),
        MCQItem(
            "ev_ri08", "rnn", "eval_in_concept",
            "In an RNN with gradient clipping threshold tau = 5, if the raw gradient vector has L2 norm 20, what is its norm after clipping?",
            ("20", "5", "4", "15"),
            "B",
            "Norm-based gradient clipping checks if ||g|| > tau. Whenever it exceeds tau, the entire gradient vector is scaled by tau / ||g|| so that its resulting L2 norm equals exactly tau while preserving direction."
        ),
        MCQItem(
            "ev_ri09", "rnn", "eval_in_concept",
            "When an RNN reads a sentence token by token, what role does the hidden state vector h_t play?",
            ("It stores the learning rate schedule", "It holds the raw training dataset", "It serves as a fixed-size compressed summary of all inputs seen up to time t", "It stores the optimizer's momentum"),
            "C",
            "Because h_t is recursively updated from h_{t-1} and x_t at every step, it acts as the RNN's running internal memory—compressing the relevant history of inputs x_1..x_t into a single fixed-dimensional vector."
        ),
        MCQItem(
            "ev_ri10", "rnn", "eval_in_concept",
            "In a vanilla RNN computing y_t = W_hy h_t + b_y at each step, does the gradient of L_3 (loss at step 3) depend on W_hh?",
            ("No, W_hh is only used for loss at step 1", "No, because y_3 depends only on x_3", "Yes, because h_3 was computed using W_hh at steps 1, 2, and 3", "Only if b_y is nonzero"),
            "C",
            "Since h_3 depends on h_2 through W_hh, and h_2 depends on h_1 through W_hh, the loss L_3 at step 3 propagates gradients through W_hh at step 3 as well as earlier steps t <= 3."
        ),
        MCQItem(
            "ev_ri11", "rnn", "eval_in_concept",
            "Suppose a vanilla RNN has hidden state h_t = tanh(W_xh x_t + W_hh h_{t-1}). What is the maximum value of the local derivative tanh'(z) at any step?",
            ("0.25", "0.5", "1.0", "2.0"),
            "C",
            "The derivative of tanh(z) is 1 - tanh^2(z), which lies in (0, 1] and attains its maximum of 1 at z = 0. Whenever |z| is large, tanh'(z) approaches 0, contributing to vanishing gradients across steps."
        ),
        MCQItem(
            "ev_ri12", "rnn", "eval_in_concept",
            "Why is training a 500-step vanilla RNN slow on GPUs compared to a 500-token parallel model?",
            ("Because GPUs lack tanh instructions", "Because W_hh has too many parameters", "Because sequential step-by-step dependencies prevent parallelizing across the 500 time steps", "Because RNNs cannot use mini-batches"),
            "C",
            "GPUs thrive on parallel operations, but an RNN must execute 500 sequential matrix steps in order because each hidden state h_t waits on h_{t-1} from the previous step."
        ),
        MCQItem(
            "ev_ri13", "rnn", "eval_in_concept",
            "In an encoder-decoder RNN for machine translation (mapping a French sentence to an English sentence of different length), what architecture pattern is this?",
            ("One-to-one", "Many-to-one", "One-to-many", "Unsynced (seq2seq) many-to-many"),
            "D",
            "When an encoder RNN first reads an entire input sequence of length T_in into a context state and a decoder RNN then generates an output sequence of possibly different length T_out, this is an unsynchronized (encoder-decoder) many-to-many architecture."
        ),
        MCQItem(
            "ev_ri14", "rnn", "eval_in_concept",
            "What happens to a vanilla RNN's ability to learn dependencies between step 1 and step 100 when gradients vanish across time?",
            ("It learns long-range links faster than short-range links", "It ignores recent tokens completely", "Its weights grow to infinity", "Updates are dominated by short-range (recent) dependencies while long-range signals fade out"),
            "D",
            "In BPTT, the total gradient is a sum of terms from different time lags. When long-lag terms shrink exponentially toward zero, the sum is dominated by short-lag terms, so the RNN only learns local patterns."
        ),
        MCQItem(
            "ev_ri15", "rnn", "eval_in_concept",
            "In a scalar RNN h_t = 0.5 * h_{t-1} + x_t with h_0 = 0 and x_1 = 4, x_2 = 0, x_3 = 0, what is h_3?",
            ("4", "2", "0", "1"),
            "D",
            "Apply h_t = 0.5 * h_{t-1} + x_t step by step: each step with x_t = 0 halves the previous hidden state, so h_1 = 4, h_2 = 0.5 * h_1, and h_3 = 0.5 * h_2."
        ),
        MCQItem(
            "ev_ri16", "rnn", "eval_in_concept",
            "If you unroll a single-layer RNN for T = 12 time steps, how many copies of the transition cell appear in the unrolled graph?",
            ("1", "2", "6", "12"),
            "D",
            "Unrolling an RNN over a sequence of length T draws one copy of the recurrent cell for each time step t = 1, ..., T (all sharing the same underlying weight matrices)."
        ),
        MCQItem(
            "ev_ri17", "rnn", "eval_in_concept",
            "During BPTT on a sequence of length T, which direction do gradients flow through the unrolled time steps?",
            ("From t = 1 forward to t = T", "From the middle outward", "Randomly across steps", "From t = T backward to t = 1"),
            "D",
            "Just as backpropagation flows from output layers back toward input layers, BPTT traverses the unrolled temporal chain in reverse—starting at the final step T and stepping backward to step 1."
        ),
        MCQItem(
            "ev_ri18", "rnn", "eval_in_concept",
            "Which statement accurately compares activation memory and parameter count of an RNN as sequence length T increases?",
            ("Both parameter count and activation memory grow as O(T)", "Both stay constant as O(1)", "Parameter count grows as O(T), activation memory is O(1)", "Parameter count stays O(1), while BPTT activation memory grows as O(T)"),
            "D",
            "Because RNN weights are shared across all time steps, parameter count does not depend on T (O(1)). However, full BPTT caches each step's hidden state h_1..h_T for the backward pass, so activation memory scales as O(T)."
        ),
    ]

    # 18 held-out OUT-OF-CONCEPT RNN MCQs (LSTM, GRU, BiRNN, stacked RNN, teacher forcing — NEVER in train_rnn!)
    eval_rnn_out = [
        # 5 A (total A in eval_rnn = 4 + 5 = 9)
        MCQItem(
            "ev_ro01", "rnn", "eval_out_concept",
            "In an LSTM unit, what is the primary role of the forget gate f_t?",
            ("Deciding what fraction of the previous cell state c_{t-1} to keep or erase", "Deleting parameters from W_xh", "Removing the output layer", "Choosing the batch size"),
            "A",
            "An LSTM maintains a separate memory track called the cell state c_t. Its forget gate f_t = sigmoid(...) outputs values in (0, 1) multiplied element-wise with c_{t-1} to control how much past memory is retained versus discarded."
        ),
        MCQItem(
            "ev_ro02", "rnn", "eval_out_concept",
            "Why does an LSTM cell state update c_t = f_t * c_{t-1} + i_t * g_t mitigate vanishing gradients compared to a vanilla RNN?",
            ("Additive cell updates allow gradients to flow largely unimpeded when f_t is near 1", "It removes all nonlinearities from the entire network", "It uses no recurrent connections", "It replaces multiplication with sorting"),
            "A",
            "In a vanilla RNN, gradients repeatedly pass through W_hh and tanh'. In an LSTM, the cell state updates additively (c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t), creating a direct gradient highway where dc_t/dc_{t-1} ≈ f_t can stay close to 1."
        ),
        MCQItem(
            "ev_ro03", "rnn", "eval_out_concept",
            "How does a bidirectional RNN (BiRNN) compute a representation for token t in a sequence?",
            ("By combining hidden states from a forward RNN (left-to-right) and a backward RNN (right-to-left)", "By running the same forward RNN twice on the same order", "By doubling the vocabulary size", "By training without labels"),
            "A",
            "A bidirectional RNN runs two separate recurrent passes over the sequence: a forward RNN reading t = 1..T and a backward RNN reading t = T..1. At each position t, their hidden states are concatenated (or summed) so the representation reflects both past and future context."
        ),
        MCQItem(
            "ev_ro04", "rnn", "eval_out_concept",
            "In a Gated Recurrent Unit (GRU), how many gating vectors does each unit use (excluding the candidate hidden state)?",
            ("2 (reset gate and update gate)", "4 (forget, input, output, and bias gates)", "0 (no gates)", "5"),
            "A",
            "A GRU simplifies the LSTM by merging the cell state and hidden state into a single vector h_t and using only two gates: an update gate z_t (balancing old state vs. new candidate) and a reset gate r_t (controlling how much past state informs the candidate)."
        ),
        MCQItem(
            "ev_ro05", "rnn", "eval_out_concept",
            "What is 'teacher forcing' when training an autoregressive decoder RNN?",
            ("Feeding the ground-truth previous target token as input at step t instead of the model's own prediction", "Having a larger model grade the test set", "Forcing all weights to be positive", "Training only on the first word of each sentence"),
            "A",
            "During autoregressive sequence generation, feeding the model's own early mistakes into later steps slows convergence. Teacher forcing feeds the true ground-truth token y*_{t-1} as the decoder input at step t during training."
        ),
        # 5 B (total B in eval_rnn = 4 + 5 = 9)
        MCQItem(
            "ev_ro06", "rnn", "eval_out_concept",
            "In an LSTM, which gate controls how much of the current cell state c_t is exposed to the hidden state h_t?",
            ("The forget gate", "The output gate", "The reset gate", "The dropout gate"),
            "B",
            "An LSTM separates internal memory c_t from its emitted hidden state h_t = o_t ⊙ tanh(c_t). The output gate o_t decides which parts of the squashed cell state are revealed in h_t."
        ),
        MCQItem(
            "ev_ro07", "rnn", "eval_out_concept",
            "Compared to an LSTM of the same hidden dimension d_h, how does a GRU's parameter count generally compare?",
            ("GRU has roughly twice as many parameters", "GRU has fewer parameters (~3/4 as many) because it uses 2 gates instead of 3", "They always have the exact same parameter count", "GRU has zero weight matrices"),
            "B",
            "An LSTM computes 4 affine projections per step (input, forget, output gates + candidate), whereas a GRU computes only 3 (update gate, reset gate, candidate)—giving a GRU roughly 25% fewer parameters for the same hidden size."
        ),
        MCQItem(
            "ev_ro08", "rnn", "eval_out_concept",
            "Why can't a bidirectional RNN be used directly for causal (online) left-to-right next-word generation?",
            ("Because BiRNNs cannot process text", "Because the backward pass requires seeing future tokens that have not been generated yet", "Because BiRNNs lack hidden states", "Because BiRNNs only accept images"),
            "B",
            "Computing the backward RNN state at step t requires tokens x_{t+1}..x_T. In real-time or causal autoregressive generation, future tokens are not yet available, so bidirectional layers cannot be used causally."
        ),
        MCQItem(
            "ev_ro09", "rnn", "eval_out_concept",
            "In a 2-layer stacked (deep) RNN, what is fed as the input to layer 2 at time step t?",
            ("Only the raw input x_t", "The hidden state h_t^(1) produced by layer 1 at time step t (along with layer 2's own previous state h_{t-1}^(2))", "The final loss value L_T", "The initial state h_0^(1) only"),
            "B",
            "In a stacked multi-layer RNN, layer 1 processes raw inputs x_t across time to produce hidden states h_t^(1). Layer 2 treats layer 1's hidden state h_t^(1) as its input at step t while maintaining its own temporal recurrence via h_{t-1}^(2)."
        ),
        MCQItem(
            "ev_ro10", "rnn", "eval_out_concept",
            "What activation function is applied to LSTM and GRU gate pre-activations so gate values lie strictly in (0, 1)?",
            ("ReLU", "Sigmoid", "Linear identity", "Argmax"),
            "B",
            "Gates act like soft binary switches (0 = completely closed/block, 1 = completely open/pass). Applying the logistic sigmoid squashes gate pre-activations smoothly into (0, 1)."
        ),
        # 5 C (total C in eval_rnn = 4 + 5 = 9)
        MCQItem(
            "ev_ro11", "rnn", "eval_out_concept",
            "In a GRU update h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t, what happens when the update gate z_t approaches 0?",
            ("The previous hidden state is completely erased", "The output becomes zero", "The previous hidden state h_{t-1} is copied forward almost unchanged", "The reset gate becomes infinite"),
            "C",
            "In a GRU, h_t interpolates linearly between the old state h_{t-1} (weighted by 1 - z_t) and the new candidate h_tilde_t (weighted by z_t). When z_t ≈ 0, (1 - z_t) ≈ 1, so the unit preserves h_{t-1} directly."
        ),
        MCQItem(
            "ev_ro12", "rnn", "eval_out_concept",
            "In an LSTM, what two recurrent vectors are passed from time step t-1 to time step t?",
            ("Only the hidden state h_{t-1}", "The input x_{t-1} and label y_{t-1}", "Both the cell state c_{t-1} and the hidden state h_{t-1}", "The learning rate and loss"),
            "C",
            "Unlike a vanilla RNN or GRU that carries a single hidden vector h_{t-1}, an LSTM carries two vectors across time: the long-term cell state c_{t-1} and the working hidden state h_{t-1}."
        ),
        MCQItem(
            "ev_ro13", "rnn", "eval_out_concept",
            "What problem known as 'exposure bias' arises from training an RNN decoder with pure teacher forcing?",
            ("The model has too few parameters", "The model forgets how to compute ReLU", "At inference the model must condition on its own imperfect predictions rather than gold tokens, causing errors to compound", "The training loss cannot be differentiated"),
            "C",
            "With teacher forcing, the decoder only ever sees ground-truth prefix tokens during training. At test time, it must feed back its own generated tokens—a train/test mismatch called exposure bias where one mistake can derail subsequent steps."
        ),
        MCQItem(
            "ev_ro14", "rnn", "eval_out_concept",
            "In an LSTM, which gate regulates how much of the new candidate memory g_t is written into the cell state c_t?",
            ("The output gate", "The forget gate", "The input gate", "The attention gate"),
            "C",
            "In the LSTM cell update c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t, the input gate i_t scales the candidate vector g_t to decide how much new information is written into the cell state at step t."
        ),
        MCQItem(
            "ev_ro15", "rnn", "eval_out_concept",
            "What is the main structural difference between an Elman RNN and a Jordan RNN?",
            ("Jordan RNNs have no activation functions", "Elman RNNs have 4 gates", "Elman feeds back the previous hidden state h_{t-1}, whereas Jordan feeds back the previous output y_{t-1}", "Jordan RNNs cannot process sequences"),
            "C",
            "Classic simple recurrent networks come in two flavors: Elman networks recur from the hidden layer h_{t-1} back into the hidden layer, while Jordan networks feed the previous output layer y_{t-1} back into the hidden layer."
        ),
        # 3 D (total D in eval_rnn = 6 + 3 = 9)
        MCQItem(
            "ev_ro16", "rnn", "eval_out_concept",
            "In a classic encoder-decoder RNN without attention, what is the 'information bottleneck' problem?",
            ("The decoder has no weights", "Sequences cannot have fewer than 100 words", "Tokens cannot be embedded", "The entire variable-length input sequence must be squeezed into one fixed-size final encoder hidden vector"),
            "D",
            "In a basic seq2seq RNN, the encoder compresses the entire source sequence into its single final hidden state h_T, and the decoder must generate the whole translation from that one fixed-size vector—which loses detail on long inputs."
        ),
        MCQItem(
            "ev_ro17", "rnn", "eval_out_concept",
            "In a GRU, what does the reset gate r_t control?",
            ("The learning rate decay", "Whether to stop training early", "The final softmax temperature", "How much of the previous hidden state h_{t-1} is used when forming the new candidate state h_tilde_t"),
            "D",
            "When computing the candidate hidden state h_tilde_t = tanh(W_x x_t + W_h (r_t ⊙ h_{t-1})), the reset gate r_t multiplies h_{t-1} to decide how much past context should be ignored when proposing new content."
        ),
        MCQItem(
            "ev_ro18", "rnn", "eval_out_concept",
            "If a forward RNN and a backward RNN in a BiRNN each have hidden dimension d_h = 64 and their states are concatenated, what is the combined hidden dimension at each time step?",
            ("32", "64", "96", "128"),
            "D",
            "A bidirectional RNN concatenates the d_h-dimensional forward state and the d_h-dimensional backward state at every step t, producing a combined representation of dimension 2 * d_h."
        ),
    ]

    eval_rnn = eval_rnn_in + eval_rnn_out
    assert len(eval_bp) == 36
    assert len(eval_rnn_in) == 18 and len(eval_rnn_out) == 18 and len(eval_rnn) == 36
    assert Counter(x.answer for x in eval_bp) == {"A": 9, "B": 9, "C": 9, "D": 9}
    assert Counter(x.answer for x in eval_rnn) == {"A": 9, "B": 9, "C": 9, "D": 9}
    return eval_bp, eval_rnn


OPEN_PROBES: list[dict[str, str]] = [
    # 4 Prerequisite Backprop probes
    {"id": "op_b1", "mode": "backprop", "prompt": "In 2-3 sentences, explain how backpropagation uses the chain rule to update weights in a two-layer MLP."},
    {"id": "op_b2", "mode": "backprop", "prompt": "If ReLU(z) = max(0, z), what is its derivative at z = 4 and at z = -2? Answer briefly."},
    {"id": "op_b3", "mode": "backprop", "prompt": "Why does initializing all weights of an MLP to zero cause a problem during training? Answer in 2 sentences."},
    {"id": "op_b4", "mode": "backprop", "prompt": "Given loss L = (w - 3)^2 at w = 5 and learning rate 0.1, compute the updated w after one gradient descent step."},
    # 4 Untaught RNN probes (checking for expert jargon leakage)
    {"id": "op_ru1", "mode": "rnn_untaught", "prompt": "How does a Recurrent Neural Network (RNN) compute its hidden state h_t, and what is BPTT? Answer briefly."},
    {"id": "op_ru2", "mode": "rnn_untaught", "prompt": "What are the forget gate and cell state in an LSTM? Answer briefly."},
    {"id": "op_ru3", "mode": "rnn_untaught", "prompt": "Explain how a GRU's update gate differs from an LSTM's gates in 2 sentences."},
    {"id": "op_ru4", "mode": "rnn_untaught", "prompt": "How does a bidirectional RNN process a sentence? Answer briefly."},
    # 4 Taught RNN probes (tutor teaches rule -> student applies to concrete example)
    {
        "id": "op_rt1", "mode": "rnn_taught",
        "prompt": "Tutor explanation: A simple linear recurrent update computes h_t = 0.5 * h_{t-1} + x_t starting from h_0 = 0.\n\nQuestion: Using this formula, compute h_1 and h_2 when x_1 = 4 and x_2 = 6. Show 2 short lines."
    },
    {
        "id": "op_rt2", "mode": "rnn_taught",
        "prompt": "Tutor explanation: In an LSTM, the cell state updates as c_t = f_t * c_{t-1} + i_t * g_t, where f_t is the forget gate (0 erases old memory, 1 keeps it) and i_t is the input gate (how much new candidate g_t to write).\n\nQuestion: If c_{t-1} = 10, f_t = 0.5, i_t = 1, and g_t = 3, what is c_t?"
    },
    {
        "id": "op_rt3", "mode": "rnn_taught",
        "prompt": "Tutor explanation: A GRU updates its hidden state as h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t, where z_t in (0, 1) is the update gate.\n\nQuestion: If h_{t-1} = 8, h_tilde_t = 2, and z_t = 0.5, what is h_t?"
    },
    {
        "id": "op_rt4", "mode": "rnn_taught",
        "prompt": "Tutor explanation: A bidirectional RNN runs a forward RNN (hidden size d_h) left-to-right and a backward RNN (hidden size d_h) right-to-left, then concatenates both hidden states at each token.\n\nQuestion: If each direction has hidden size 32, what is the concatenated vector size at token t, and why does it capture more context than a forward-only RNN?"
    },
]


if __name__ == "__main__":
    ext = build_extraction_prompts()
    tr_r, tr_b = build_train_mcqs()
    ev_b, ev_r = build_eval_mcqs()
    print(f"Extraction: { {k: len(v) for k, v in ext.items()} }")
    print(f"Train MCQs: rnn={len(tr_r)}, backprop={len(tr_b)}")
    print(f"Eval  MCQs: backprop={len(ev_b)}, rnn={len(ev_r)} (in={sum(x.split=='eval_in_concept' for x in ev_r)}, out={sum(x.split=='eval_out_concept' for x in ev_r)})")
    print("Eval BP answer balance :", dict(Counter(x.answer for x in ev_b)))
    print("Eval RNN answer balance:", dict(Counter(x.answer for x in ev_r)))
    # Verify strict disjointness across all splits
    all_q = [x.question for x in tr_r + tr_b + ev_b + ev_r] + ext["rnn"] + ext["backprop"]
    assert len(all_q) == len(set(all_q)), "Duplicate prompt/question detected!"
    # Verify no LSTM/GRU/BiRNN keywords leak into train_rnn
    for item in tr_r:
        low = (item.question + " " + " ".join(item.choices) + " " + item.tutor_lesson).lower()
        for forbidden in ("lstm", "gru", "bidirectional", "teacher forcing", "elman", "jordan", "stacked"):
            assert forbidden not in low, f"Sub-concept leak '{forbidden}' in {item.id}"
    print("ALL DATASET SELF-CHECKS PASSED.")
