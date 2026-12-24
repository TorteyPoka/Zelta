"""Training loss and scores."""
import numpy as np
import torch
import torch.nn.functional as F

from .data import IGNORE

BINS = 200


def water_loss(logits, labels, miss_weight=0.7, edge_weight=3.0):
    """Pixel loss plus overlap loss. Weighted towards the water's edge and against missed water."""
    logits = logits.float()
    valid = (labels != IGNORE).float().unsqueeze(1)
    target = (labels == 1).float().unsqueeze(1)

    # A pixel is near an edge if its 7x7 surroundings hold both water and dry ground.
    grown = F.max_pool2d(target, 7, 1, 3)
    shrunk = 1 - F.max_pool2d(((1 - target) * valid), 7, 1, 3)
    weight = valid * (1 + (edge_weight - 1) * ((grown > 0) & (shrunk < 1)).float())
    pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pixel = (pixel * weight).sum() / weight.sum().clamp(min=1)

    # Tversky loss over the whole batch, so all-dry images do not make it unstable.
    prob = torch.sigmoid(logits) * valid
    hit = (prob * target).sum()
    missed = ((1 - prob) * target).sum()
    false = (prob * (1 - target)).sum()
    overlap = 1 - (hit + 1) / (hit + miss_weight * missed + (1 - miss_weight) * false + 1)
    return pixel + overlap


class Scores:
    """Counts pixels by predicted probability, so every cut-off can be scored from one pass."""

    def __init__(self):
        self.water = np.zeros(BINS)
        self.dry = np.zeros(BINS)

    def add(self, prob, labels):
        bins = (prob * BINS).long().clamp(0, BINS - 1)
        self.water += torch.bincount(bins[labels == 1], minlength=BINS).cpu().numpy()
        self.dry += torch.bincount(bins[labels == 0], minlength=BINS).cpu().numpy()

    def at(self, threshold):
        i = int(round(threshold * BINS))
        hit, missed, false = self.water[i:].sum(), self.water[:i].sum(), self.dry[i:].sum()
        ratio = lambda a, b: float(a / b) if b else 0.0
        return {"iou": ratio(hit, hit + missed + false), "dice": ratio(2 * hit, 2 * hit + missed + false),
                "precision": ratio(hit, hit + false), "recall": ratio(hit, hit + missed)}

    def best_threshold(self, beta):
        """Cut-off with the highest F-beta score. beta above 1 favours recall."""
        def score(threshold):
            s = self.at(threshold)
            bottom = beta ** 2 * s["precision"] + s["recall"]
            return (1 + beta ** 2) * s["precision"] * s["recall"] / bottom if bottom else 0.0
        return max(np.arange(0.1, 0.91, 0.05).round(2).tolist(), key=score)
