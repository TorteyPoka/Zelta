"""Export a trained model to ONNX for a small device."""
import json

import torch

from .model import load_checkpoint


def export_onnx(weights, out):
    import onnx
    model, checkpoint = load_checkpoint(weights)
    size = checkpoint["config"]["image_size"]
    torch.onnx.export(model, (torch.zeros(1, 3, size, size),), str(out), input_names=["image"],
                      output_names=["water_logit"], dynamo=True, external_data=False)
    proto = onnx.load(str(out))
    onnx.helper.set_model_props(proto, {"zelta": json.dumps(
        {"image_size": size, "threshold": checkpoint["threshold"]})})
    onnx.save(proto, str(out))
    return out
