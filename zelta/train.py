"""Training, evaluation and model comparison."""
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import WaterDataset, check_dataset, split_pairs
from .metrics import Scores, water_loss
from .model import build_model, load_checkpoint, save_checkpoint


def best_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _loader(pairs, config, train=False):
    return DataLoader(WaterDataset(pairs, config.image_size, train), batch_size=config.batch_size,
                      shuffle=train, drop_last=train and len(pairs) > config.batch_size,
                      num_workers=config.workers, pin_memory=torch.cuda.is_available())


def _autocast(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.no_grad()
def score_model(model, loader, device, config):
    """Returns (mean loss, Scores, per-frame list of (true water share, Scores))."""
    model.eval()
    total, scores, frames, batches = 0.0, Scores(), [], 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with _autocast(device):
            logits = model(images)
        total += water_loss(logits, labels, config.miss_weight, config.edge_weight).item()
        batches += 1
        prob = torch.sigmoid(logits.float())[:, 0]
        scores.add(prob, labels)
        for p, l in zip(prob, labels):
            frame = Scores()
            frame.add(p, l)
            frames.append(frame)
    return total / max(1, batches), scores, frames


def frame_rates(frames, threshold, min_share=0.002):
    """How often whole pictures go wrong, which matters more to an alarm than single pixels."""
    i = int(round(threshold * len(frames[0].water)))
    wet = [f for f in frames if f.water.sum() > 0]
    dry = [f for f in frames if f.water.sum() == 0]
    missed = sum(f.at(threshold)["recall"] < 0.5 for f in wet)
    false = sum(f.dry[i:].sum() > min_share * f.dry.sum() for f in dry)
    return {"water_images": len(wet), "missed_water_images": int(missed),
            "dry_images": len(dry), "false_alarm_images": int(false)}


def train(data_dir, config, out_dir, init_from=None, resume=False, device=None):
    device = device or best_device()
    out = Path(out_dir)
    last_path, best_path = out / "last.pt", out / "best.pt"
    if (last_path.exists() or best_path.exists()) and not resume:
        raise FileExistsError(f"{out} already holds a training run. Use another --out, or --resume to continue it")
    if resume and not last_path.exists():
        raise FileNotFoundError(f"There is no training run to resume in {out}")

    report = check_dataset(data_dir)
    print(report)
    if not report.ok:
        raise ValueError("The dataset does not follow the format, so training did not start")
    random.seed(config.seed), np.random.seed(config.seed), torch.manual_seed(config.seed)

    out.mkdir(parents=True, exist_ok=True)
    splits_file = out / "splits.json"
    if resume:
        saved, by_name = json.loads(splits_file.read_text()), {p.name: p for p in report.pairs}
        if set(by_name) != {n for names in saved.values() for n in names}:
            raise ValueError("The dataset changed since this run began. Start a new run with another --out")
        sets = {s: [by_name[n] for n in names] for s, names in saved.items()}
    else:
        sets, note = split_pairs(report.pairs, config.val_ratio, config.test_ratio, config.seed)
        print(note)
        splits_file.write_text(json.dumps({s: [p.name for p in ps] for s, ps in sets.items()}, indent=1))
    print("Images:", {s: len(ps) for s, ps in sets.items()}, "| device:", device)

    fresh = not resume and init_from is None
    model = build_model(config.architecture, config.encoder, config.encoder_weights if fresh else None)
    if init_from:
        source = torch.load(init_from, map_location="cpu", weights_only=True)
        for key in ("architecture", "encoder"):
            if source["config"][key] != getattr(config, key):
                raise ValueError(f"{init_from} uses {key} {source['config'][key]}, not {getattr(config, key)}")
        model.load_state_dict(source["model"])
    model.to(device)
    average = copy.deepcopy(model).eval()   # running average of the weights; usually scores better

    encoder = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": config.lr_encoder},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": config.lr_decoder},
    ], weight_decay=config.weight_decay)
    loaders = {s: _loader(ps, config, s == "train") for s, ps in sets.items()}
    steps = len(loaders["train"]) * config.epochs
    warmup = max(1, min(500, steps // 20))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warmup, 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    start, step, best, stale, history = 0, 0, -1.0, 0, []
    if resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["config"] != config.to_dict():
            raise ValueError("The settings changed since this run began. Start a new run with another --out")
        model.load_state_dict(state["raw_model"])
        average.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, step, best, stale, history = (state[k] for k in ("epoch", "step", "best", "stale", "history"))

    for epoch in range(start, config.epochs):
        if stale >= config.patience:
            print(f"No improvement for {stale} epochs, so training stopped.")
            break
        began, total = time.time(), 0.0
        model.train()
        for images, labels in tqdm(loaders["train"], leave=False, desc=f"epoch {epoch + 1}"):
            images, labels = images.to(device), labels.to(device)
            with _autocast(device):
                logits = model(images)
            loss = water_loss(logits, labels, config.miss_weight, config.edge_weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            total += loss.item()
            keep = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(average.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - keep) if a.is_floating_point() else a.copy_(b)

        val_loss, scores, _ = score_model(average, loaders["val"], device, config)
        threshold = scores.best_threshold(config.threshold_beta)
        result = scores.at(threshold)
        # Rank epochs by the whole range of cut-offs' best IoU, not by the recall-leaning one.
        quality = max(scores.at(t)["iou"] for t in np.arange(0.1, 0.91, 0.05))
        improved = quality > best
        best, stale = (quality, 0) if improved else (best, stale + 1)
        history.append({"epoch": epoch + 1, "train_loss": total / len(loaders["train"]), "val_loss": val_loss,
                        "threshold": threshold, "best_iou": quality, **result})
        print(f"epoch {epoch + 1:3d}  loss {history[-1]['train_loss']:.3f}/{val_loss:.3f}  "
              f"IoU {result['iou']:.3f}  recall {result['recall']:.3f}  precision {result['precision']:.3f}  "
              f"{time.time() - began:.0f}s{'  saved' if improved else ''}")
        if improved:
            save_checkpoint(best_path, average, config, threshold, val=result)
        save_checkpoint(last_path, average, config, threshold, raw_model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch + 1, step=step, best=best, stale=stale,
                        history=history)
        (out / "history.json").write_text(json.dumps(history, indent=1))
    return best_path


def evaluate(weights, data_dir, splits=None, device=None):
    """Score a model on the held-out test images of its run, or on every pair in data_dir if splits is None."""
    from .config import TrainConfig
    device = device or best_device()
    model, checkpoint = load_checkpoint(weights, device)
    config = TrainConfig(**checkpoint["config"])
    report = check_dataset(data_dir)
    if not report.ok:
        raise ValueError(f"The dataset does not follow the format\n{report}")
    pairs = report.pairs
    if splits:
        names = set(json.loads(Path(splits).read_text())["test"])
        pairs = [p for p in pairs if p.name in names]
        if len(pairs) != len(names):
            raise ValueError("Some test images of this run are missing from the dataset")
    _, scores, frames = score_model(model, _loader(pairs, config), device, config)
    threshold = checkpoint["threshold"]
    return {"images": len(pairs), "threshold": threshold, **scores.at(threshold), **frame_rates(frames, threshold)}


def compare(data_dir, configs, out_dir, device=None):
    """Train several setups on the same split and rank them by validation IoU. The test set stays unused."""
    rows = []
    for name, config in configs.items():
        print(f"\n=== {name} ===")
        train(data_dir, config, Path(out_dir) / name, device=device)
        history = json.loads((Path(out_dir) / name / "history.json").read_text())
        rows.append({"setup": name, "val_iou": max(h["best_iou"] for h in history)})
    return sorted(rows, key=lambda r: -r["val_iou"])
