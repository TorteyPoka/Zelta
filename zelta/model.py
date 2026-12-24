"""Building, saving and loading the water model."""
import segmentation_models_pytorch as smp
import torch


def build_model(architecture, encoder, encoder_weights=None):
    """One output channel: the raw water score (logit) of each pixel."""
    return smp.create_model(architecture, encoder_name=encoder, encoder_weights=encoder_weights,
                            in_channels=3, classes=1)


def save_checkpoint(path, model, config, threshold, **extra):
    torch.save({"model": model.state_dict(), "config": config.to_dict(),
                "threshold": float(threshold), **extra}, path)


def load_checkpoint(path, device="cpu"):
    """Returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["architecture"], config["encoder"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
