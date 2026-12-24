import zipfile

import cv2
import numpy as np
import pytest

from notebook_code import (IGNORE, Pair, TrainConfig, WaterDataset, build_public_dataset, check_dataset, find_pairs,
                           read_mask, split_pairs, to_input, train)
from scenes import write_dataset


@pytest.fixture
def dataset(tmp_path):
    write_dataset(tmp_path / "d", 40)
    return tmp_path / "d"


def save_mask(path, array):
    cv2.imwrite(str(path), array.astype(np.uint8))
    return path


def test_good_dataset_is_ready(dataset):
    report = check_dataset(dataset)
    assert report.ok, str(report)
    assert len(report.pairs) == 40 and report.dry_images >= 8


def test_mask_white_is_water(tmp_path):
    m = np.zeros((20, 20))
    m[:5] = 255
    assert read_mask(save_mask(tmp_path / "m.png", m)).sum() == 100


@pytest.mark.parametrize("mask, words", [
    (np.ones((20, 20)), "not white"),                              # 0 and 1 instead of 0 and 255
    (np.full((20, 20), 128), "grey"),
    (np.tile(np.array([255, 0, 0]), (20, 20, 1)), "colours"),
])
def test_wrong_masks_are_refused(tmp_path, mask, words):
    with pytest.raises(ValueError, match=words):
        read_mask(save_mask(tmp_path / "m.png", mask))


def test_problems_are_reported(dataset):
    next((dataset / "masks").iterdir()).unlink()
    victim = sorted((dataset / "masks").iterdir())[5]
    save_mask(victim, np.zeros((10, 10)))
    report = check_dataset(dataset)
    assert not report.ok
    assert any("no mask" in p for p in report.problems) and any("10x10" in p for p in report.problems)


def test_no_training_when_a_mask_is_missing(dataset, tmp_path):
    (dataset / "masks/7.png").unlink()
    with pytest.raises(ValueError, match="did not start"):
        train(dataset, TrainConfig(), tmp_path / "out", device="cpu")
    assert not (tmp_path / "out").exists()


def test_numbers_are_sorted_as_numbers(dataset):
    assert [p.name for p in find_pairs(dataset)[0]] == [str(i) for i in range(1, 41)]


def test_split_keeps_neighbours_together(dataset):
    pairs = find_pairs(dataset)[0] * 5      # 200 pictures, so runs of 5
    for i, pair in enumerate(pairs):
        pairs[i] = Pair(str(i), pair.image, pair.mask)
    sets = split_pairs(pairs, 0.15, 0.15)
    where = {p.name: name for name, members in sets.items() for p in members}
    assert len(where) == 200 and len(sets["train"]) >= 130 and len(sets["val"]) >= 20 and len(sets["test"]) >= 20
    assert all(len({where[str(i + j)] for j in range(5)}) == 1 for i in range(0, 200, 5))


def test_padding_is_ignored_and_labels_stay_binary(dataset):
    for train in (False, True):
        image, label = WaterDataset(find_pairs(dataset)[0], 128, train)[1]
        assert image.shape == (3, 128, 128) and set(label.unique().tolist()) <= {0, 1, IGNORE}
    image, label = WaterDataset(find_pairs(dataset)[0], 128)[1]
    # 320x180 shrinks to 96x54 inside a 16 px margin.
    assert (label[16:70, 16:112] != IGNORE).all() and (label != IGNORE).sum() == 54 * 96


def test_portrait_input():
    tensor, area = to_input(np.zeros((400, 200, 3), np.uint8), 128)
    assert tensor.shape == (3, 128, 128) and tensor[0][area].shape == (96, 48)


def test_public_dataset_builder(tmp_path):
    """ADE20K labels become pairs named 1.jpg and 1.png with water white and everything else black."""
    wet = np.full((40, 40), 14, np.uint8); wet[:10] = 61          # earth and river
    dry = np.full((40, 40), 4, np.uint8)                          # floor
    tub = dry.copy(); tub[:10] = 38
    unlabelled = np.zeros((40, 40), np.uint8); unlabelled[:10] = 61
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for i, label in enumerate([wet, dry, tub, unlabelled, wet, dry, dry]):
            z.writestr(f"ADE/annotations/training/p{i}.png", cv2.imencode(".png", label)[1].tobytes())
            z.writestr(f"ADE/images/training/p{i}.jpg", cv2.imencode(".jpg", np.dstack([label] * 3))[1].tobytes())
    build_public_dataset(tmp_path / "a.zip", tmp_path / "out")
    pairs, problems = find_pairs(tmp_path / "out")
    assert not problems and [(p.image.name, p.mask.name) for p in pairs] == [(f"{i}.jpg", f"{i}.png") for i in range(1, 5)]
    assert sorted(int(read_mask(p.mask).sum()) for p in pairs) == [0, 0, 400, 400]
