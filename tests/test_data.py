import cv2
import numpy as np
import pytest

from zelta.convert import convert_labels
from zelta.data import IGNORE, WaterDataset, check_dataset, find_pairs, read_mask, split_pairs, to_input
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


def test_split_keeps_scenes_together(dataset):
    sets, _ = split_pairs(find_pairs(dataset)[0], 0.15, 0.15)
    scenes = [{p.scene for p in s} for s in sets.values()]
    assert not (scenes[0] & scenes[1] or scenes[0] & scenes[2] or scenes[1] & scenes[2])
    assert sum(len(s) for s in sets.values()) == 40 and len(sets["train"]) >= 24


def test_split_without_scene_names_warns(dataset):
    pairs = find_pairs(dataset)[0]
    for p in pairs:
        p.scene = ""
    sets, note = split_pairs(pairs, 0.15, 0.15)
    assert "too good" in note and all(sets.values())


def test_scenes_csv(dataset):
    names = [p.name for p in find_pairs(dataset)[0]]
    (dataset / "scenes.csv").write_text("name,scene\n" + "\n".join(f"{n}.jpg,s{i % 8}" for i, n in enumerate(names)))
    pairs, problems = find_pairs(dataset)
    assert not problems and len({p.scene for p in pairs}) == 8


def test_padding_is_ignored_and_labels_stay_binary(dataset):
    for train in (False, True):
        image, label = WaterDataset(find_pairs(dataset)[0], 128, train)[1]
        assert image.shape == (3, 128, 128) and set(label.unique().tolist()) <= {0, 1, IGNORE}
    image, label = WaterDataset(find_pairs(dataset)[0], 128)[1]
    assert (label[72:] == IGNORE).all() and (label[:72] != IGNORE).all()


def test_portrait_input():
    tensor, shape = to_input(np.zeros((400, 200, 3), np.uint8), 128)
    assert tensor.shape == (3, 128, 128) and shape == (128, 64)


def test_convert_ids_and_colours(tmp_path):
    for d in ("i", "l", "c"):
        (tmp_path / d).mkdir()
    ids = np.zeros((20, 20)); ids[:10] = 7; ids[10:12] = 9
    colour = np.zeros((20, 20, 3)); colour[:10] = [255, 0, 0]   # OpenCV writes BGR, so this is RGB 0,0,255
    cv2.imwrite(str(tmp_path / "i/a.jpg"), np.zeros((20, 20, 3), np.uint8))
    save_mask(tmp_path / "l/a_ids.png", ids)
    save_mask(tmp_path / "c/a.png", colour)
    assert convert_labels(tmp_path / "i", tmp_path / "l", tmp_path / "o1", water_ids=[7, 9], ignore_suffix="_ids") == (1, [])
    assert read_mask(tmp_path / "o1/masks/a.png").sum() == 240
    convert_labels(tmp_path / "i", tmp_path / "c", tmp_path / "o2", water_colours=[[0, 0, 255]])
    assert read_mask(tmp_path / "o2/masks/a.png").sum() == 200
