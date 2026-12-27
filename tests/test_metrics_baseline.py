import numpy as np
import pytest

from kidney_stone.baseline import HUThresholdBaseline
from kidney_stone.features import FEATURE_NAMES
from kidney_stone.metrics import (accuracy, balanced_accuracy,
                                  confusion_matrix, expected_calibration_error,
                                  log_loss, macro_f1, per_class_prf,
                                  roc_auc_ovr, summarise)


def test_confusion_matrix_counts():
    cm = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 2], 3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert cm.sum() == 4


def test_accuracy_and_balanced():
    y, p = [0, 0, 0, 1], [0, 0, 1, 1]
    assert accuracy(y, p) == 0.75
    assert balanced_accuracy(y, p, 2) == pytest.approx((2 / 3 + 1) / 2)


def test_perfect_macro_f1():
    y = [0, 1, 2, 3] * 5
    assert macro_f1(y, y, 4) == 1.0


def test_per_class_prf_values():
    rows = per_class_prf([0, 0, 1, 1], [0, 1, 1, 1], 2)
    assert rows[0]["precision"] == 1.0
    assert rows[0]["recall"] == 0.5
    assert rows[1]["support"] == 2


def test_log_loss_perfect_vs_uniform():
    y = np.array([0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    uniform = np.full((2, 2), 0.5)
    assert log_loss(y, perfect) < 1e-9
    assert log_loss(y, uniform) == pytest.approx(np.log(2))


def test_roc_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    assert roc_auc_ovr(y, perfect, 2)["macro"] == 1.0
    flat = np.full((4, 2), 0.5)
    assert roc_auc_ovr(y, flat, 2)["macro"] == pytest.approx(0.5)


def test_ece_perfect_calibration_low():
    y = np.array([0, 1] * 50)
    probs = np.tile([0.99, 0.01], (100, 1))
    probs[1::2] = [0.01, 0.99]
    assert expected_calibration_error(y, probs) < 0.02


def test_summarise_keys():
    y = np.array([0, 1, 2, 3])
    probs = np.eye(4)
    out = summarise(y, probs, 4, ["a", "b", "c", "d"])
    assert out["accuracy"] == 1.0
    assert set(out["per_class"]) == {"a", "b", "c", "d"}
    assert len(out["confusion_matrix"]) == 4


def _baseline_data():
    rng = np.random.default_rng(0)
    centres = [1.05, 0.45, 0.79, 0.69]  # hu_mean in HU/1000 units
    X = np.zeros((400, len(FEATURE_NAMES)))
    y = np.repeat(np.arange(4), 100)
    idx = FEATURE_NAMES.index("hu_mean")
    X[:, idx] = np.concatenate(
        [rng.normal(c, 0.08, 100) for c in centres])
    return X, y


def test_baseline_learns_centroids_and_thresholds():
    X, y = _baseline_data()
    base = HUThresholdBaseline().fit(X, y)
    assert base.centroids_[0] == pytest.approx(1.05, abs=0.03)
    assert base.centroids_[1] == pytest.approx(0.45, abs=0.03)
    assert len(base.thresholds_hu_) == 3
    assert base.thresholds_hu_ == sorted(base.thresholds_hu_)
    assert base.sorted_classes_[0] == 1  # uric acid lowest


def test_baseline_predicts_and_probabilities():
    X, y = _baseline_data()
    base = HUThresholdBaseline().fit(X, y)
    probs = base.predict_proba(X)
    assert probs.shape == (400, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (base.predict(X) == y).mean() > 0.75


def test_baseline_unfitted_raises():
    with pytest.raises(RuntimeError):
        HUThresholdBaseline().predict_proba(np.zeros((2, len(FEATURE_NAMES))))


def test_baseline_uses_only_mean_hu():
    X, y = _baseline_data()
    base = HUThresholdBaseline().fit(X, y)
    X2 = X.copy()
    X2[:, 0] += 100.0  # perturb an unrelated feature
    assert np.array_equal(base.predict(X), base.predict(X2))
