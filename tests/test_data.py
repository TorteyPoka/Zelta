import json

import cv2
import numpy as np
import pytest

from notebook_code import (IGNORE, Pair, TrainConfig, WaterDataset, cached_sample, check_dataset, find_pairs, load_sample,
                           mask_difference, read_mask, read_outline, split_pairs, to_input, train)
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
    next((dataset / "_mask_png").iterdir()).unlink()
    victim = sorted((dataset / "_mask_png").iterdir())[5]
    save_mask(victim, np.zeros((10, 10)))
    report = check_dataset(dataset)
    assert not report.ok
    assert any("missing from _mask_png" in p for p in report.problems) and any("10x10" in p for p in report.problems)


@pytest.mark.parametrize("gone", ["_mask_png/7.png", "_mask_json/7.json"])
def test_no_training_when_a_mask_is_missing(dataset, tmp_path, gone):
    (dataset / gone).unlink()
    with pytest.raises(ValueError, match="did not start"):
        train(dataset, TrainConfig(), tmp_path / "out", device="cpu")
    assert not (tmp_path / "out").exists()


def pack_brush(painted):
    """Compress a True/False picture the way Label Studio does, mixing repeated and single values."""
    values = np.repeat(painted.ravel().astype(np.uint8) * 255, 4)
    bits = f"{len(values):032b}{7:05b}" + "".join(f"{n - 1:04b}" for n in (3, 4, 8, 16))
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], len(values)]):
        while start < end:
            run = min(end - start, 65536)
            if run < 8:
                bits += "000" + f"{run - 1:03b}" + f"{values[start]:08b}" * run
            else:
                bits += "111" + f"{run - 1:016b}" + f"{values[start]:08b}"
            start += run
    bits += "0" * (-len(bits) % 8)
    return [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]


def brush(label, painted, **extra):
    return {"type": "brushlabels", "original_width": painted.shape[1], "original_height": painted.shape[0],
            "image_rotation": 0, "value": {"format": "rle", "rle": pack_brush(painted), "brushlabels": [label]}, **extra}


def annotation(*areas, image="/data/local-files/?d=_image%5C1.jpg", **extra):
    return {"id": 10, "result": list(areas), "was_cancelled": False, "task": {"data": {"image": image}}, **extra}


def outline(tmp_path, data, shape=(60, 80)):
    (tmp_path / "1").write_text(json.dumps(data))
    return read_outline(tmp_path / "1", shape)


POND = np.zeros((60, 80), bool)
POND[10:40, 5:70] = True
POND[20, 7:10] = False


def test_label_studio_brush_masks(tmp_path):
    drawn = outline(tmp_path, annotation(brush("water", POND), brush("non-water", ~POND)))
    assert (drawn == POND).all()
    assert outline(tmp_path, annotation()).sum() == 0      # a dry picture


def test_later_areas_cover_earlier_ones(tmp_path):
    rock = np.zeros_like(POND)
    rock[25:30, 30:40] = True
    assert (outline(tmp_path, annotation(brush("Water", POND), brush("non-water", rock))) == (POND & ~rock)).all()


def test_annotations_are_matched_by_the_picture_inside_them(dataset):
    """Label Studio names its files by annotation number, without an ending."""
    folder = dataset / "_mask_json"
    for number in range(1, 41):
        data = json.loads((folder / f"{number}.json").read_text())
        data["task"] = {"data": {"image": f"/data/local-files/?d=_image%5C{number}.jpg"}}
        (folder / f"{number}.json").unlink()
        (folder / str(41 - number)).write_text(json.dumps(data))
    report = check_dataset(dataset)
    assert report.ok and len(report.pairs) == 40, str(report)


@pytest.mark.parametrize("data, words", [
    ({"foo": 1}, "not a Label Studio annotation"),
    ([1, 2], "not a Label Studio annotation"),
    (annotation(brush("pool", POND)), "add it to WATER_LABELS"),
    (annotation(brush("water", POND, type="rectanglelabels")), "rectanglelabels"),
    (annotation(brush("water", POND, original_width=81)), "81x60"),
    (annotation(brush("water", POND, value={"brushlabels": ["water"], "rle": [0, 0, 1]})), "damaged"),
    (annotation(brush("water", POND, value=None)), "incomplete"),
    (annotation(was_cancelled=True), "skipped"),
])
def test_unclear_json_is_refused(tmp_path, data, words):
    with pytest.raises(ValueError, match=words):
        outline(tmp_path, data)


def test_masks_that_disagree_are_refused(dataset):
    path = dataset / "_mask_json/3.json"
    data = json.loads(path.read_text())
    good = json.loads(path.read_text())
    data["result"] = []
    path.write_text(json.dumps(data))
    assert any("only the PNG" in p for p in check_dataset(dataset).problems)
    data["result"] = [brush("water", np.ones((180, 320), bool))]
    path.write_text(json.dumps(data))
    assert any("disagree" in p for p in check_dataset(dataset).problems)
    path.write_text(json.dumps(good))
    assert check_dataset(dataset).ok


def test_edge_differences_are_allowed():
    a = np.zeros((1000, 1000), np.uint8); a[300:] = 1
    b = np.zeros((1000, 1000), np.uint8); b[306:] = 1
    c = np.zeros((1000, 1000), np.uint8); c[400:] = 1
    assert mask_difference(a, b) == 0 and mask_difference(a, c) > 0.09


def test_names_with_mask_endings(dataset):
    (dataset / "_mask_png/4.png").rename(dataset / "_mask_png/4_mask.png")
    (dataset / "_mask_json/5.json").rename(dataset / "_mask_json/5_mask_json.json")
    assert check_dataset(dataset).ok


def test_numbers_are_sorted_as_numbers(dataset):
    assert [p.name for p in find_pairs(dataset)[0]] == [str(i) for i in range(1, 41)]


def test_split_keeps_neighbours_together(dataset):
    pairs = find_pairs(dataset)[0] * 5      # 200 pictures, so runs of 5
    for i, pair in enumerate(pairs):
        pairs[i] = Pair(str(i), pair.image, pair.mask, pair.outline)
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


def test_label_joins_both_masks(tmp_path):
    """Pixels on which the PNG and the JSON differ are not learned from."""
    png = POND.copy()
    png[10:12] = False
    cv2.imwrite(str(tmp_path / "1.jpg"), np.zeros((60, 80, 3), np.uint8))
    save_mask(tmp_path / "1.png", png * 255)
    (tmp_path / "1").write_text(json.dumps(annotation(brush("water", POND))))
    pair = Pair("1", tmp_path / "1.jpg", tmp_path / "1.png", tmp_path / "1")
    _, label = load_sample(pair, 80)
    assert (label[10:12, 5:70] == IGNORE).all() and (label[13:19, 5:70] == 1).all() and (label[45:] == 0).all()
    image, small = load_sample(pair, 40)
    assert image.shape == (30, 40, 3) and small.shape == (30, 40) and set(np.unique(small)) <= {0, 1, IGNORE}
    assert (cached_sample(pair, 40)[1] == small).all() and (cached_sample(pair, 40)[1] == small).all()


def test_annotation_file_name_is_used_when_its_picture_is_unknown(dataset):
    path = dataset / "_mask_json/6.json"
    data = json.loads(path.read_text())
    data["task"] = {"data": {"image": "/data/local-files/?d=_image%5CIMG_2041.jpg"}}
    path.write_text(json.dumps(data))
    assert check_dataset(dataset).ok
