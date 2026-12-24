"""Run a trained model on single frames."""
import json

import cv2
import numpy as np

from .data import to_input


class WaterDetector:
    """Loads best.pt or an exported .onnx file. Call it with an RGB uint8 frame."""

    def __init__(self, weights, device=None, flip=True, threshold=None, min_area=0.0005):
        self.flip, self.min_area = flip, min_area
        if str(weights).endswith(".onnx"):
            import onnxruntime
            session = onnxruntime.InferenceSession(str(weights), providers=onnxruntime.get_available_providers())
            meta = json.loads(session.get_modelmeta().custom_metadata_map["zelta"])
            self._run = lambda batch: np.concatenate(
                [session.run(None, {"image": item[None]})[0] for item in batch])
        else:
            import torch
            from .model import load_checkpoint
            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model, checkpoint = load_checkpoint(weights, device)
            meta = {"image_size": checkpoint["config"]["image_size"], "threshold": checkpoint["threshold"]}

            def run(batch):
                with torch.inference_mode():
                    return model(torch.from_numpy(batch).to(device)).float().cpu().numpy()
            self._run = run
        self.size = meta["image_size"]
        self.threshold = threshold if threshold is not None else meta["threshold"]

    def probability(self, frame) -> np.ndarray:
        """Water probability per pixel, at the model's working size (not the frame's)."""
        tensor, (height, width) = to_input(frame, self.size)
        batch = [tensor[:, :height, :width]]
        if self.flip:   # average with the mirrored frame: slower, a little more accurate
            batch.append(batch[0][:, :, ::-1])
        padded = np.zeros((len(batch), 3, self.size, self.size), np.float32)
        for target, item in zip(padded, batch):
            target[:, :height, :width] = item
        logits = self._run(padded)[:, 0, :height, :width]
        prob = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        return (prob[0] + prob[1][:, ::-1]) / 2 if self.flip else prob[0]

    def __call__(self, frame) -> np.ndarray:
        """Boolean water mask at the working size, without tiny specks."""
        mask = (self.probability(frame) >= self.threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_area * mask.size
        keep[0] = False
        return keep[labels]


def full_size(mask, frame):
    """Scale a working-size mask back to the frame."""
    return cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
