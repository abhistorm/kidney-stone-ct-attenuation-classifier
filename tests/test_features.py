import numpy as np
import pytest

from kidney_stone.config import DatasetConfig
from kidney_stone.data import generate_dataset
from kidney_stone.features import (FEATURE_NAMES, Standardiser, extract_batch,
                                   extract_features, segment)

SMALL = DatasetConfig(train_patients_per_class=4, val_patients_per_class=2,
                      test_patients_per_class=2, patches_per_patient=2)


@pytest.fixture(scope="module")
def split():
    return generate_dataset(SMALL)["train"]


def test_feature_vector_length_and_finite(split):
    feats = extract_features(split.images[0])
    assert feats.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(feats).all()


def test_feature_names_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert len(FEATURE_NAMES) >= 40


def test_extract_batch_shape(split):
    X = extract_batch(split.images[:5])
    assert X.shape == (5, len(FEATURE_NAMES))
    assert np.isfinite(X).all()


def test_segment_recovers_stone(split):
    ious = []
    for i in range(len(split)):
        seg = segment(split.images[i])
        inter = (seg & split.masks[i]).sum()
        union = (seg | split.masks[i]).sum()
        ious.append(inter / union)
    assert np.mean(ious) > 0.75


def test_segment_blank_image_defined():
    seg = segment(np.full((48, 48), 40.0))
    assert seg.any()  # fallback keeps features defined


def test_hu_mean_feature_tracks_mask_mean(split):
    idx = FEATURE_NAMES.index("hu_mean")
    for i in range(6):
        feats = extract_features(split.images[i])
        mask_mean = split.images[i][split.masks[i]].mean() / 1000
        assert feats[idx] == pytest.approx(mask_mean, abs=0.12)


def test_hu_histogram_sums_to_one(split):
    feats = extract_features(split.images[0])
    hist = [feats[FEATURE_NAMES.index(f"hu_hist_{i}")] for i in range(8)]
    assert sum(hist) == pytest.approx(1.0, abs=0.05)
    assert all(0 <= h <= 1 for h in hist)


def test_lbp_histogram_sums_to_one(split):
    feats = extract_features(split.images[0])
    lbp = [feats[FEATURE_NAMES.index(f"lbp_{i}")] for i in range(10)]
    assert sum(lbp) == pytest.approx(1.0, abs=1e-6)


def test_shape_features_in_range(split):
    feats = extract_features(split.images[0])
    for name in ("mask_area_frac", "compactness", "eccentricity", "extent"):
        value = feats[FEATURE_NAMES.index(name)]
        assert 0.0 <= value <= 1.0, name


def test_standardiser_zero_mean_unit_std(split):
    X = extract_batch(split.images)
    Z = Standardiser().fit_transform(X)
    assert np.abs(Z.mean(axis=0)).max() < 1e-9
    assert np.abs(Z.std(axis=0) - 1).max() < 0.05


def test_standardiser_unfitted_raises():
    with pytest.raises(RuntimeError):
        Standardiser().transform(np.zeros((2, 3)))


def test_features_deterministic(split):
    a = extract_features(split.images[1])
    b = extract_features(split.images[1])
    assert np.array_equal(a, b)
