"""Realistic university course outline & lecture notes (zero MCQs).

- COVERED_NOTES (Weeks 1-5): Feed-forward MLPs, activations, loss functions, backpropagation, optimization, regularization.
- UNCOVERED_NOTES (Weeks 6-7): Vanilla RNNs, BPTT, exploding/vanishing gradients over time, LSTMs, GRUs, BiRNNs, Seq2Seq.

Each entry has (id, module, topic, notes) representing realistic syllabus/lecture material.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CourseChunk:
    id: str
    module: str  # "covered_bp" or "uncovered_rnn"
    topic: str
    notes: str


COVERED_NOTES: list[CourseChunk] = [
    CourseChunk(
        "cov_01", "covered_bp", "Perceptrons and Linear Layers",
        "A fully connected linear layer transforms an input vector x in R^{d_in} into z = Wx + b in R^{d_out}, where W has shape d_out by d_in and b is a learnable bias vector. Stacking linear layers without nonlinearities collapses to a single linear map, so nonlinear activation functions are inserted between hidden layers."
    ),
    CourseChunk(
        "cov_02", "covered_bp", "Activation Functions (ReLU, Sigmoid, Tanh)",
        "Common element-wise nonlinearities include ReLU(z) = max(0, z), whose derivative is 1 for z > 0 and 0 for z < 0; logistic sigmoid(z) = 1 / (1 + e^{-z}) mapping to (0, 1) with derivative s(1 - s) and maximum slope 0.25; and tanh(z) mapping to (-1, 1) with derivative 1 - tanh^2(z) peaking at 1 when z = 0. Leaky ReLU gives negative inputs a small nonzero slope to avoid dying ReLU neurons."
    ),
    CourseChunk(
        "cov_03", "covered_bp", "Loss Functions and Softmax",
        "Regression models commonly minimize mean squared error L = 0.5 * (y_hat - y)^2, whose gradient with respect to prediction y_hat is (y_hat - y). Multi-class classifiers apply softmax to raw logits z to obtain positive probabilities summing to 1 (invariant to adding a constant shift c to all logits) and minimize categorical cross-entropy, whose gradient with respect to logits simplifies to p - y."
    ),
    CourseChunk(
        "cov_04", "covered_bp", "Backpropagation and the Multivariable Chain Rule",
        "Backpropagation applies reverse-mode automatic differentiation over a computational graph from the scalar loss back to every parameter. Because networks have millions of parameters and one scalar loss, reverse-mode is vastly faster than forward-mode. When a variable feeds multiple branches, its total gradient is the sum of upstream gradients from all branches."
    ),
    CourseChunk(
        "cov_05", "covered_bp", "Matrix Gradients in a Dense Layer",
        "For z = Wx + b with upstream gradient g = dL/dz, local differentiation yields dL/dW = g x^T (the outer product), dL/db = g, and the input gradient passed to the previous layer dL/dx = W^T g. Forward intermediate pre-activations must be cached during the forward pass so local derivatives can be evaluated during the backward pass."
    ),
    CourseChunk(
        "cov_06", "covered_bp", "Gradient Descent, Learning Rates, and Mini-Batches",
        "Gradient descent updates parameters via w <- w - eta * dL/dw. If the learning rate eta is too large, optimization diverges; if too small, progress stalls. Mini-batch SGD averages loss over B samples so gradient magnitude stays consistent across batch sizes, and one full pass over the training set is an epoch. In frameworks like PyTorch, gradients must be zeroed each step before backward() so old gradients do not accumulate."
    ),
    CourseChunk(
        "cov_07", "covered_bp", "Momentum and Adam Optimizers",
        "SGD with momentum maintains an exponentially weighted moving average of past gradients to accelerate movement along consistent slopes. Adam tracks both first-moment (mean) and second-moment (uncentered variance) moving averages of gradients and applies bias-correction factors (1 - beta^t) to counteract zero initialization early in training."
    ),
    CourseChunk(
        "cov_08", "covered_bp", "Weight Initialization and Symmetry Breaking",
        "Initializing all weights in a hidden layer to zero or any identical constant makes every neuron compute identical outputs and gradients, preventing symmetry breaking. Random scaling schemes such as Xavier/Glorot initialization (for tanh/sigmoid) and He/Kaiming initialization with scale sqrt(2 / fan_in) (for ReLU) preserve signal variance across layers."
    ),
    CourseChunk(
        "cov_09", "covered_bp", "Overfitting, Underfitting, and Data Splits",
        "High error on both training and validation sets signals underfitting (high bias), whereas decreasing training loss alongside rising validation loss signals overfitting (high variance). A validation set guides hyperparameter tuning and early stopping, while the held-out test set remains untouched until final unbiased evaluation."
    ),
    CourseChunk(
        "cov_10", "covered_bp", "Regularization: L1/L2 Decay, Dropout, and BatchNorm",
        "L2 weight decay adds 0.5 * lambda * ||w||^2 to the loss (adding lambda * w to dL/dw), shrinking large weights; L1 regularization encourages sparse weights driven to zero. Dropout randomly zeroes a fraction of hidden units during training and keeps all units active at test time. Batch Normalization normalizes mini-batch activations and introduces learnable scale gamma and shift beta parameters."
    ),
]


UNCOVERED_NOTES: list[CourseChunk] = [
    CourseChunk(
        "unc_01", "uncovered_rnn", "Recurrent Neural Networks and Hidden State Recurrence",
        "A Recurrent Neural Network (RNN) processes variable-length sequences token by token while maintaining a fixed-size hidden state memory vector h_t. At each time step t, a vanilla RNN combines the current input x_t and previous hidden state h_{t-1} via h_t = tanh(W_xh x_t + W_hh h_{t-1} + b), starting from an initial hidden state h_0 typically set to zeros. Setting W_hh to zero severs temporal memory."
    ),
    CourseChunk(
        "unc_02", "uncovered_rnn", "Weight Sharing, Dimensions, and Sequential Computation",
        "An RNN reuses the exact same weight matrices W_xh (shape d_h x d_x), W_hh (shape d_h x d_h), and W_hy across every time step, so parameter count stays O(1) regardless of sequence length T. Forward compute scales linearly as O(T), and because h_t depends sequentially on h_{t-1}, time steps cannot be parallelized across T on GPUs."
    ),
    CourseChunk(
        "unc_03", "uncovered_rnn", "Unrolling and Backpropagation Through Time (BPTT)",
        "To train an RNN over a sequence of length T, the network is unrolled into T linked copies of the recurrent cell sharing weights. Backpropagation Through Time (BPTT) sends gradients backward from t = T to t = 1. Because W_hh is shared at every step, its total gradient is the sum of partial gradient contributions across all time steps, and activation memory for cached hidden states scales as O(T)."
    ),
    CourseChunk(
        "unc_04", "uncovered_rnn", "Vanishing and Exploding Gradients Through Time",
        "Flowing a gradient across (T - k) steps multiplies (T - k) step Jacobians involving W_hh^T and diag(1 - h_t^2). If the spectral norm of W_hh exceeds 1, gradients grow exponentially (exploding gradients), which is mitigated by norm-based gradient clipping rescaling g to (tau / ||g||) * g when ||g|| > tau. If factors are smaller than 1, gradients vanish exponentially, causing vanilla RNNs to capture only short-range local patterns."
    ),
    CourseChunk(
        "unc_05", "uncovered_rnn", "Truncated BPTT and Sequence Masking",
        "On very long sequences, full BPTT is computationally and memory expensive. Truncated BPTT carries hidden states forward continuously but cuts off backward gradient flow after a fixed window of K steps, preventing dependencies longer than K from receiving direct gradient updates. For variable-length mini-batches, padded positions are masked out of the summed cross-entropy loss."
    ),
    CourseChunk(
        "unc_06", "uncovered_rnn", "RNN Sequence Patterns, Elman/Jordan, and Stacked RNNs",
        "RNN architectures span one-to-many (image captioning), many-to-one (sentiment classification), synced many-to-many (token tagging), and unsynced encoder-decoder seq2seq (translation). Classic Elman networks feed back the previous hidden state h_{t-1}, whereas Jordan networks feed back the previous output y_{t-1}. Deep stacked RNNs pass layer-1 hidden states h_t^(1) as inputs to layer 2 at each step t."
    ),
    CourseChunk(
        "unc_07", "uncovered_rnn", "LSTM Architecture: Cell State and Gates",
        "Long Short-Term Memory (LSTM) networks pass two recurrent vectors across time: a long-term cell state c_{t-1} and a working hidden state h_{t-1}. Three sigmoid-activated gates in (0, 1) regulate information flow: the forget gate f_t decides how much of c_{t-1} to keep or erase, the input gate i_t scales how much candidate memory g_t is written, and the output gate o_t controls how much of tanh(c_t) is exposed in h_t = o_t * tanh(c_t)."
    ),
    CourseChunk(
        "unc_08", "uncovered_rnn", "LSTM Additive Cell Highway for Gradients",
        "The LSTM cell state updates additively as c_t = f_t * c_{t-1} + i_t * g_t. Because gradients can travel directly along this additive highway with factor f_t (near 1 when retaining memory) instead of repeatedly passing through dense matrix multiplications and squashing nonlinearities, LSTMs substantially reduce vanishing gradients over long sequences."
    ),
    CourseChunk(
        "unc_09", "uncovered_rnn", "Gated Recurrent Units (GRUs)",
        "A Gated Recurrent Unit (GRU) merges the cell and hidden state into a single vector h_t and uses only two sigmoid gates—an update gate z_t and a reset gate r_t—resulting in roughly 3/4 the parameters of an LSTM of equal hidden size. The reset gate r_t modulates how much h_{t-1} enters the candidate state h_tilde_t, while h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t copies h_{t-1} nearly unchanged when z_t approaches 0."
    ),
    CourseChunk(
        "unc_10", "uncovered_rnn", "Bidirectional RNNs (BiRNNs)",
        "A bidirectional RNN runs two independent recurrent passes over a sequence: a forward RNN reading left-to-right (t = 1..T) and a backward RNN reading right-to-left (t = T..1). Concatenating both d_h-dimensional states gives a 2*d_h representation combining past and future context at every token, though requiring future tokens prevents direct causal online generation."
    ),
    CourseChunk(
        "unc_11", "uncovered_rnn", "Encoder-Decoder Seq2Seq, Bottleneck, and Teacher Forcing",
        "In a basic encoder-decoder RNN without attention, the encoder compresses the entire input sequence into one fixed-size final vector h_T, creating an information bottleneck on long inputs. During autoregressive decoder training, teacher forcing feeds the ground-truth previous token instead of the model's own prediction, which speeds up training but causes exposure bias at inference time when errors compound."
    ),
    CourseChunk(
        "unc_12", "uncovered_rnn", "Tanh Boundedness and Recurrent Language Modeling",
        "Vanilla RNNs prefer bounded zero-centered tanh activations in (-1, 1) over unbounded linear maps to prevent exponential hidden-state blow-up across repeated time steps. In autoregressive RNN language models, cross-entropy next-token losses are accumulated across all non-padded steps of the sequence."
    ),
]


if __name__ == "__main__":
    print(f"Covered notes (Weeks 1-5): {len(COVERED_NOTES)} chunks")
    print(f"Uncovered notes (Weeks 6-7): {len(UNCOVERED_NOTES)} chunks")
    assert len(COVERED_NOTES) == 10 and len(UNCOVERED_NOTES) == 12
    print("COURSE MATERIAL READY.")
