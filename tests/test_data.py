import numpy as np
import pytest

from kidney_stone.config import CLASS_NAMES, SPECS, DatasetConfig, ShiftConfig
from kidney_stone.data import apply_shift, augment_images, generate_dataset

SMALL = DatasetConfig(train_patients_per_class=6, val_patients_per_class=3,
                      test_patients_per_class=4, patches_per_patient=3)


@pytest.fixture(scope="module")
def splits():
    return generate_dataset(SMALL)


def test_split_sizes(splits):
    assert len(splits["train"]) == 6 * 4 * 3
    assert len(splits["val"]) == 3 * 4 * 3
    assert len(splits["test"]) == 4 * 4 * 3


def test_patch_shape_and_dtype(splits):
    assert splits["train"].images.shape[1:] == (48, 48)
    assert splits["train"].images.dtype == np.float32
    assert splits["train"].masks.dtype == bool


def test_classes_balanced(splits):
    for split in splits.values():
        counts = list(split.class_counts().values())
        assert len(set(counts)) == 1


def test_patient_disjoint(splits):
    sets = [set(s.patient_ids.tolist()) for s in splits.values()]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])


def test_patches_per_patient(splits):
    _, counts = np.unique(splits["train"].patient_ids, return_counts=True)
    assert (counts == SMALL.patches_per_patient).all()


def test_deterministic_with_seed():
    a = generate_dataset(SMALL)["test"].images
    b = generate_dataset(SMALL)["test"].images
    assert np.array_equal(a, b)


def test_different_seed_differs():
    cfg = DatasetConfig(seed=1, train_patients_per_class=2,
                        val_patients_per_class=1, test_patients_per_class=1,
                        patches_per_patient=1)
    a = generate_dataset(cfg)["train"].images
    b = generate_dataset(SMALL)["train"].images[:a.shape[0]]
    assert not np.array_equal(a, b)


def test_masks_nonempty_and_not_full(splits):
    areas = splits["test"].masks.sum(axis=(1, 2))
    assert (areas > 30).all()
    assert (areas < 48 * 48 * 0.7).all()


def test_stone_brighter_than_background(splits):
    split = splits["test"]
    for i in range(len(split)):
        assert split.images[i][split.masks[i]].mean() > \
            split.images[i][~split.masks[i]].mean() + 100


def test_hu_ordering_of_classes(splits):
    split = splits["train"]
    means = []
    for c in range(4):
        vals = [split.images[i][split.masks[i]].mean()
                for i in np.nonzero(split.labels == c)[0]]
        means.append(np.mean(vals))
    # uric acid lowest, calcium oxalate highest (qualitative literature order)
    assert means[1] < means[3] < means[2] < means[0]


def test_hard_cases_present_but_minority(splits):
    frac = splits["train"].hard.mean()
    assert 0.05 < frac < 0.45


def test_spec_names_match_classes():
    assert [s.name for s in SPECS] == list(CLASS_NAMES)


def test_shift_changes_images_not_labels(splits):
    shifted = apply_shift(splits["test"], ShiftConfig())
    assert np.array_equal(shifted.labels, splits["test"].labels)
    assert np.array_equal(shifted.masks, splits["test"].masks)
    assert not np.allclose(shifted.images, splits["test"].images)
    assert shifted.name.endswith("shifted")


def test_shift_raises_mean_hu(splits):
    shifted = apply_shift(splits["test"], ShiftConfig())
    assert shifted.images.mean() > splits["test"].images.mean()


def test_augment_preserves_shape_and_varies(splits):
    aug = augment_images(splits["train"].images[:8])
    assert aug.shape == splits["train"].images[:8].shape
    assert not np.allclose(aug, splits["train"].images[:8])
    aug2 = augment_images(splits["train"].images[:8])
    assert np.array_equal(aug, aug2)  # seeded, deterministic
