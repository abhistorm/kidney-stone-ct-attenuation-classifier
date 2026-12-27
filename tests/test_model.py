import numpy as np
import pytest

from kidney_stone.config import TrainConfig
from kidney_stone.model import MLP, softmax


def _toy(n=240, dim=12, classes=4, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 2.2, (classes, dim))
    y = rng.integers(0, classes, n)
    X = centres[y] + rng.normal(0, 1.0, (n, dim))
    return X, y


def test_softmax_rows_sum_to_one():
    p = softmax(np.random.default_rng(0).normal(0, 3, (10, 4)))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert (p >= 0).all()


def test_softmax_numerically_stable():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.isfinite(p).all()
    assert p.argmax() == 1


def test_predict_proba_shape():
    model = MLP(12, 4, TrainConfig(hidden_dims=(16, 8)))
    X, _ = _toy(20)
    assert model.predict_proba(X).shape == (20, 4)
    assert model.predict(X).shape == (20,)


def test_parameter_count():
    model = MLP(10, 4, TrainConfig(hidden_dims=(8,)))
    assert model.count_parameters() == 10 * 8 + 8 + 8 * 4 + 4


def test_gradient_check():
    # No dropout / no label smoothing so the numeric check is exact.
    cfg = TrainConfig(hidden_dims=(10, 6), dropout=0.0, label_smoothing=0.0,
                      weight_decay=1e-4, seed=3)
    model = MLP(8, 4, cfg)
    X, y = _toy(16, dim=8, seed=1)
    assert model.gradient_check(X, y) < 1e-4


def test_training_reduces_loss_and_learns():
    X, y = _toy(320)
    cfg = TrainConfig(hidden_dims=(32, 16), epochs=35, batch_size=32,
                      dropout=0.0, patience=35)
    model = MLP(12, 4, cfg).fit(X, y)
    assert model.history["train_loss"][-1] < model.history["train_loss"][0]
    assert (model.predict(X) == y).mean() > 0.85


def test_early_stopping_restores_best():
    X, y = _toy(320)
    Xv, yv = _toy(120, seed=5)
    cfg = TrainConfig(hidden_dims=(32, 16), epochs=60, batch_size=32,
                      patience=4)
    model = MLP(12, 4, cfg)
    model.fit(X, y, Xv, yv,
              val_metric=lambda m: float((m.predict(Xv) == yv).mean()))
    assert model.best_epoch >= 0
    assert len(model.history["val_macro_f1"]) <= 60
    best = max(model.history["val_macro_f1"])
    assert float((model.predict(Xv) == yv).mean()) == pytest.approx(best, abs=1e-9)


def test_dropout_inactive_at_inference():
    model = MLP(12, 4, TrainConfig(hidden_dims=(16,), dropout=0.5))
    X, _ = _toy(10)
    assert np.array_equal(model.predict_proba(X), model.predict_proba(X))


def test_deterministic_initialisation():
    a = MLP(12, 4, TrainConfig(seed=11))
    b = MLP(12, 4, TrainConfig(seed=11))
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights))
