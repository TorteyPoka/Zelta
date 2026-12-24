"""Turn another dataset's labels into Zelta's black and white masks."""
import shutil
from pathlib import Path

import cv2
import numpy as np

from .data import _by_stem


def convert_labels(images_dir, labels_dir, out_dir, water_ids=None, water_colours=None, ignore_suffix=""):
    """Write out_dir/images and out_dir/masks. Water is given by label numbers or by RGB colours.

    ignore_suffix drops an ending that only the label files have, such as "_labelIds".
    Returns (pairs written, images that had no label).
    """
    if bool(water_ids) == bool(water_colours):
        raise ValueError("Give either water label numbers or water colours")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    images = _by_stem(Path(images_dir))
    labels = {stem.removesuffix(ignore_suffix): p for stem, p in _by_stem(Path(labels_dir)).items()}
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    written = 0
    for name in sorted(images.keys() & labels.keys()):
        if water_ids:
            label = _read_ids(labels[name])
            water = np.isin(label, list(water_ids))
        else:
            label = cv2.imread(str(labels[name]), cv2.IMREAD_COLOR)
            if label is None:
                raise ValueError(f"Could not read {labels[name]}")
            rgb = label[..., ::-1]
            water = np.zeros(rgb.shape[:2], bool)
            for colour in water_colours:
                water |= (rgb == np.array(colour, np.uint8)).all(axis=2)
        shutil.copy2(images[name], out / "images" / images[name].name)
        cv2.imwrite(str(out / "masks" / f"{name}.png"), water.astype(np.uint8) * 255)
        written += 1
    return written, sorted(images.keys() - labels.keys())


def _read_ids(path):
    """Label numbers of each pixel. Palette PNGs keep their numbers instead of their display colours."""
    from PIL import Image
    with Image.open(path) as image:
        if image.mode not in ("L", "P", "I", "I;16", "1"):
            raise ValueError(f"{path} stores colours, not label numbers; use water colours instead")
        return np.array(image).astype(np.int64)
