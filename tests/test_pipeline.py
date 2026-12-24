"""Train a tiny model for one epoch, then use, resume, export and run it."""
import json

import cv2
import numpy as np
import pytest
import torch

from zelta.config import DeviceConfig, TrainConfig
from zelta.data import IGNORE
from zelta.detect import WaterDetector
from zelta.export import export_onnx
from zelta.live import TiltLog, Zelta, run_picture, run_stream
from zelta.metrics import Scores, water_loss
from zelta.__main__ import main
from zelta.train import evaluate, train
from scenes import scene, write_dataset

TINY = dict(architecture="Unet", encoder="mobilenet_v2", encoder_weights=None, image_size=64, batch_size=4, workers=0)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    write_dataset(root / "data", 40, size=(90, 160))
    best = train(root / "data", TrainConfig(**TINY, epochs=1), root / "out", device="cpu")
    return root, best


def test_run_files_and_test_scores(trained):
    root, best = trained
    result = evaluate(best, root / "data", root / "out/splits.json", device="cpu")
    assert result["images"] == len(json.loads((root / "out/splits.json").read_text())["test"])
    assert 0 <= result["iou"] <= 1
    json.dumps(result)


def test_command_line(trained, tmp_path, capsys):
    root, best = trained
    assert main(["check", str(root / "data")]) == 0
    assert main(["evaluate", str(best), str(root / "data")]) == 0
    picture = next((root / "data/images").iterdir())
    assert main(["run", str(best), str(picture), "--out", str(tmp_path / "p.png")]) == 0
    assert "NOT READY" not in capsys.readouterr().out and (tmp_path / "p.png").exists()


def test_finished_run_is_not_overwritten(trained):
    root, _ = trained
    with pytest.raises(FileExistsError):
        train(root / "data", TrainConfig(**TINY, epochs=1), root / "out", device="cpu")


def test_resume_and_init_from(trained, tmp_path):
    root, best = trained
    train(root / "data", TrainConfig(**TINY, epochs=1), root / "out", resume=True, device="cpu")
    train(root / "data", TrainConfig(**TINY, epochs=1), tmp_path / "b", init_from=best, device="cpu")
    assert (tmp_path / "b/best.pt").exists()


def test_onnx_gives_the_same_answer(trained, tmp_path):
    _, best = trained
    frame, _ = scene(1.5)
    export_onnx(best, tmp_path / "m.onnx")
    a = WaterDetector(best, device="cpu").probability(frame)
    b = WaterDetector(tmp_path / "m.onnx").probability(frame)
    assert a.shape == (36, 64) and np.abs(a - b).max() < 1e-3


def test_picture_and_video(trained, tmp_path):
    _, best = trained
    app = Zelta(best, DeviceConfig(), device="cpu")
    frame, mask = scene(1.5)
    app.detector = lambda f: mask > 0         # a perfect detector, to test everything after it
    cv2.imwrite(str(tmp_path / "p.png"), frame[..., ::-1])
    level, water, _ = run_picture(app, tmp_path / "p.png", tmp_path / "marked.png")
    assert level.name == "DANGER" and water.distance_m == pytest.approx(1.5, rel=0.1)
    assert (tmp_path / "marked.png").exists()

    writer = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for _ in range(20):
        writer.write(frame[..., ::-1])
    writer.release()
    changes = run_stream(app, tmp_path / "v.mp4", out=tmp_path / "o.mp4", events=tmp_path / "e.jsonl")
    assert [c["level"] for c in changes] == ["FAULT", "DANGER"]
    assert (tmp_path / "o.mp4").stat().st_size > 0

    (tmp_path / "t.csv").write_text("time_s,pitch_deg,roll_deg\n0,15,0\n")
    app = Zelta(best, DeviceConfig(), device="cpu")
    app.detector = lambda f: np.zeros((180, 320), bool)
    changes = run_stream(app, tmp_path / "v.mp4", TiltLog(tmp_path / "t.csv"))
    assert changes[-1] == {**changes[-1], "level": "FAULT", "detail": "no tilt reading"}


def test_walk_towards_a_pool(trained):
    """With perfect detection and a swaying body, DANGER comes before the child is 2 m away, but not far before."""
    app = Zelta(trained[1], DeviceConfig(), device="cpu")
    raised_at = None
    for i in range(80):
        true, pitch, roll = 5 - 0.05 * i, 15 + 5 * np.sin(i * 0.9), 4 * np.sin(i * 0.45)
        frame, mask = scene(true, pitch, roll, seed=3)
        app.detector = lambda f: mask > 0
        level, *_ = app.step(i / 10, frame, (pitch, roll))
        if level.name == "DANGER" and raised_at is None:
            raised_at = true
    assert 2.0 <= raised_at <= 2.8, raised_at


def test_scores_and_loss():
    labels = torch.tensor([[1, 1, 0, 0, IGNORE]])
    scores = Scores()
    scores.add(torch.tensor([[0.9, 0.2, 0.8, 0.1, 0.9]]), labels)
    s = scores.at(0.5)
    assert (s["precision"], s["recall"]) == (0.5, 0.5) and s["iou"] == pytest.approx(1 / 3)
    label = torch.zeros(1, 32, 32, dtype=torch.long)
    label[:, 16:] = 1
    good = (label.float() * 2 - 1).unsqueeze(1) * 10
    assert water_loss(good, label) < 0.01 < 1 < water_loss(-good, label)
    label[:, :4] = IGNORE
    worse = good.clone()
    worse[:, :, :4] = 10
    assert torch.isclose(water_loss(worse, label), water_loss(good, label), atol=1e-3)
