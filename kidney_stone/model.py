"""Multilayer perceptron implemented from scratch in NumPy.

Manual forward/backward passes, He initialisation, ReLU hidden layers,
inverted dropout during training, label smoothing, Adam optimisation with
bias correction, L2 weight decay, mini-batching and early stopping on a
validation metric with best-weight restoration. No autograd, no frameworks.
"""
from __future__ import annotations

import copy

import numpy as np

from .config import TrainConfig


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, input_dim: int, num_classes: int,
                 config: TrainConfig | None = None):
        self.cfg = config or TrainConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        dims = [input_dim, *self.cfg.hidden_dims, num_classes]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(self.rng.normal(0, scale, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.history = {"train_loss": [], "val_macro_f1": [], "val_accuracy": []}
        self.best_epoch = -1

    # -- forward ---------------------------------------------------------
    def _forward(self, X, training=False):
        activations, preacts, drop_masks = [X], [], []
        h = X
        for layer in range(len(self.weights) - 1):
            z = h @ self.weights[layer] + self.biases[layer]
            preacts.append(z)
            h = np.maximum(z, 0.0)
            if training and self.cfg.dropout > 0:
                keep = 1.0 - self.cfg.dropout
                mask = (self.rng.random(h.shape) < keep) / keep
                h = h * mask
                drop_masks.append(mask)
            else:
                drop_masks.append(None)
            activations.append(h)
        logits = h @ self.weights[-1] + self.biases[-1]
        return logits, activations, preacts, drop_masks

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, *_ = self._forward(np.asarray(X, dtype=np.float64))
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def count_parameters(self) -> int:
        return int(sum(w.size + b.size
                       for w, b in zip(self.weights, self.biases)))

    # -- loss / gradients -------------------------------------------------
    def _loss_and_grads(self, X, y):
        n, classes = X.shape[0], self.weights[-1].shape[1]
        logits, acts, preacts, drop_masks = self._forward(X, training=True)
        probs = softmax(logits)
        eps = self.cfg.label_smoothing
        targets = np.full_like(probs, eps / classes)
        targets[np.arange(n), y] += 1.0 - eps
        loss = -float((targets * np.log(np.clip(probs, 1e-12, 1))).sum() / n)
        loss += 0.5 * self.cfg.weight_decay * sum(
            float((w ** 2).sum()) for w in self.weights)

        dlogits = (probs - targets) / n
        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        dh = None
        for layer in reversed(range(len(self.weights))):
            delta = dlogits if layer == len(self.weights) - 1 else dh
            grad_w[layer] = acts[layer].T @ delta \
                + self.cfg.weight_decay * self.weights[layer]
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                dh = delta @ self.weights[layer].T
                if drop_masks[layer - 1] is not None:
                    dh = dh * drop_masks[layer - 1]
                dh = dh * (preacts[layer - 1] > 0)
        return loss, grad_w, grad_b

    def gradient_check(self, X, y, eps=1e-6, num_checks=12) -> float:
        """Max relative error between analytic and numeric gradients."""
        _, grad_w, _ = self._loss_and_grads(X, y)
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(num_checks):
            layer = int(rng.integers(0, len(self.weights)))
            i = int(rng.integers(0, self.weights[layer].shape[0]))
            j = int(rng.integers(0, self.weights[layer].shape[1]))
            original = self.weights[layer][i, j]
            self.weights[layer][i, j] = original + eps
            plus, *_ = self._loss_and_grads(X, y)
            self.weights[layer][i, j] = original - eps
            minus, *_ = self._loss_and_grads(X, y)
            self.weights[layer][i, j] = original
            numeric = (plus - minus) / (2 * eps)
            analytic = grad_w[layer][i, j]
            denom = max(1e-8, abs(numeric) + abs(analytic))
            worst = max(worst, abs(numeric - analytic) / denom)
        return float(worst)

    # -- training ----------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, val_metric=None):
        """Train with Adam; early-stop on val_metric(model) if provided."""
        cfg = self.cfg
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        step = 0
        best_score, best_state, stale = -np.inf, None, 0
        n = X.shape[0]
        for epoch in range(cfg.epochs):
            order = self.rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, cfg.batch_size):
                idx = order[start:start + cfg.batch_size]
                loss, grad_w, grad_b = self._loss_and_grads(X[idx], y[idx])
                epoch_loss += loss * len(idx); seen += len(idx)
                step += 1
                for layer in range(len(self.weights)):
                    for params, grads, m, v in (
                            (self.weights, grad_w, m_w, v_w),
                            (self.biases, grad_b, m_b, v_b)):
                        m[layer] = beta1 * m[layer] + (1 - beta1) * grads[layer]
                        v[layer] = beta2 * v[layer] + (1 - beta2) * grads[layer] ** 2
                        m_hat = m[layer] / (1 - beta1 ** step)
                        v_hat = v[layer] / (1 - beta2 ** step)
                        params[layer] -= cfg.learning_rate * m_hat / (
                            np.sqrt(v_hat) + adam_eps)
            self.history["train_loss"].append(epoch_loss / max(seen, 1))
            if X_val is not None and val_metric is not None:
                score = float(val_metric(self))
                pred = self.predict(X_val)
                self.history["val_macro_f1"].append(score)
                self.history["val_accuracy"].append(
                    float((pred == y_val).mean()))
                if score > best_score + 1e-5:
                    best_score, stale = score, 0
                    self.best_epoch = epoch
                    best_state = (copy.deepcopy(self.weights),
                                  copy.deepcopy(self.biases))
                else:
                    stale += 1
                    if stale >= cfg.patience:
                        break
        if best_state is not None:
            self.weights, self.biases = best_state
        return self
