"""The dataset format, its checks, the scene-safe split and the training images.

    my_dataset/
        images/pool01_0001.jpg   original RGB image
        masks/pool01_0001.png    same name and size: water white (255), everything else black (0)
        scenes.csv               optional, columns name,scene
"""
import csv
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IGNORE = 255          # label for padding, left out of the loss and the metrics
GREY_TOLERANCE = 40   # JPEG masks are not perfectly black and white
MAX_GREY = 0.02       # share of in-between pixels allowed in a mask


@dataclass
class Pair:
    name: str
    image: Path
    mask: Path
    scene: str = ""


def read_image(path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """Return 1 for water and 0 for non-water, or raise if the mask is not black and white."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("could not be read")
    if raw.dtype != np.uint8:
        raise ValueError(f"is {raw.dtype}, expected an 8-bit image")
    if raw.ndim == 3:
        colour = raw[..., :3].astype(np.int16)
        if (np.ptp(colour, axis=2) > GREY_TOLERANCE).mean() > MAX_GREY:
            raise ValueError("has colours; use `python -m zelta convert` to turn it into black and white")
        raw = raw[..., 0]
    top = int(raw.max())
    if 0 < top <= GREY_TOLERANCE:
        raise ValueError(f"has a highest value of {top}, so its water is not white (255); "
                         "use `python -m zelta convert`")
    grey = ((raw > GREY_TOLERANCE) & (raw < 255 - GREY_TOLERANCE)).mean()
    if grey > MAX_GREY:
        raise ValueError(f"has {grey:.0%} grey pixels; only black and white are allowed")
    return (raw > 127).astype(np.uint8)


def _by_stem(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")
    found = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in EXTENSIONS and not path.name.startswith("."):
            if path.stem in found:
                raise ValueError(f"Two files share the name {path.stem} in {folder}")
            found[path.stem] = path
    return found


def find_pairs(root) -> tuple[list[Pair], list[str]]:
    """Match images to masks by name. Returns the pairs and a list of problems."""
    root = Path(root)
    images, masks = _by_stem(root / "images"), _by_stem(root / "masks")
    problems = [f"{images[n].name}: no mask with this name" for n in sorted(images.keys() - masks.keys())]
    problems += [f"{masks[n].name}: no image with this name" for n in sorted(masks.keys() - images.keys())]
    pairs = [Pair(n, images[n], masks[n]) for n in sorted(images.keys() & masks.keys())]

    scenes_file = root / "scenes.csv"
    if scenes_file.exists():
        with open(scenes_file, newline="") as f:
            scenes = {Path(row["name"]).stem: row["scene"] for row in csv.DictReader(f)}
        for pair in pairs:
            pair.scene = scenes.get(pair.name, "")
            if not pair.scene:
                problems.append(f"{pair.name}: missing from scenes.csv")
    else:
        for pair in pairs:
            pair.scene = re.sub(r"[_\-. ]?\d+$", "", pair.name)
    return pairs, problems


@dataclass
class Report:
    pairs: list[Pair]
    problems: list[str]
    warnings: list[str] = field(default_factory=list)
    water_share: float = 0.0
    dry_images: int = 0

    @property
    def ok(self):
        return bool(self.pairs) and not self.problems

    def __str__(self):
        lines = [f"Image and mask pairs: {len(self.pairs)}",
                 f"Scenes: {len({p.scene for p in self.pairs})}",
                 f"Water pixels: {self.water_share:.1%}",
                 f"Images with no water: {self.dry_images}"]
        lines += [f"WARNING  {w}" for w in self.warnings]
        lines += [f"PROBLEM  {p}" for p in self.problems[:20]]
        if len(self.problems) > 20:
            lines.append(f"PROBLEM  ...and {len(self.problems) - 20} more")
        lines.append("READY to train" if self.ok else "NOT READY: fix the problems above")
        return "\n".join(lines)


def check_dataset(root) -> Report:
    """Open every pair and confirm it follows the format."""
    pairs, problems = find_pairs(root)
    report = Report(pairs, problems)
    if not pairs:
        report.problems.append("no image and mask pairs found")
        return report

    def inspect(pair):
        try:
            mask = read_mask(pair.mask)
        except ValueError as error:
            return f"{pair.mask.name} {error}"
        try:
            shape = read_image(pair.image).shape[:2]
        except ValueError as error:
            return str(error)
        if shape != mask.shape:
            return f"{pair.name}: image is {shape[1]}x{shape[0]} but mask is {mask.shape[1]}x{mask.shape[0]}"
        return float(mask.mean())

    with ThreadPoolExecutor() as pool:
        results = list(pool.map(inspect, pairs))
    shares = [r for r in results if isinstance(r, float)]
    report.problems += [r for r in results if isinstance(r, str)]
    if shares:
        report.water_share = float(np.mean(shares))
        report.dry_images = sum(s == 0 for s in shares)
        if report.water_share == 0:
            report.problems.append("no mask contains any water")
        if report.water_share > 0.6:
            report.warnings.append("most pixels are white; check that white means water, not background")
        if report.dry_images < 0.1 * len(shares):
            report.warnings.append("few images without water; add dry floors, roads, glass and shadows "
                                   "(with all-black masks) to reduce false alarms")
    if len(pairs) < 10:
        report.problems.append("at least 10 pairs are needed to make training, validation and test sets")
    return report


def split_pairs(pairs, val_ratio, test_ratio, seed=42):
    """Split so that no scene is in two sets. Returns (sets, note)."""
    ratios = {"train": 1 - val_ratio - test_ratio, "val": val_ratio, "test": test_ratio}
    scenes = defaultdict(list)
    for pair in pairs:
        scenes[pair.scene].append(pair)
    note = f"Split by {len(scenes)} scenes; no scene is in two sets."
    if len(scenes) < 5 or max(map(len, scenes.values())) > ratios["train"] * len(pairs):
        # Too few scenes to split on. Neighbouring names are often neighbouring video
        # frames, so keep runs of them together instead of shuffling single images.
        size = max(1, len(pairs) // 40)
        ordered = sorted(pairs, key=lambda p: p.name)
        scenes = {i: ordered[i:i + size] for i in range(0, len(ordered), size)}
        note = ("Could not tell the scenes apart, so near-identical images may be in both the training "
                "and test sets and the scores may look too good. Name files like pool01_0001.jpg or "
                "add scenes.csv.")
    groups = list(scenes.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    sets = {name: [] for name in ratios}
    for group in groups:
        # Fill whichever set is proportionally furthest from its target size.
        target = min(sets, key=lambda s: (len(sets[s]) + len(group)) / (ratios[s] * len(pairs)))
        sets[target].extend(group)
    if not all(sets.values()):
        raise ValueError("The dataset is too small to make training, validation and test sets")
    return sets, note


def letterbox(image, size, interpolation=cv2.INTER_AREA):
    """Fit the long side to `size` and return the resized image without padding."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, new, interpolation=interpolation)


def to_input(image, size):
    """RGB uint8 to a normalised 3 x size x size array. Also returns the unpadded height and width."""
    small = letterbox(image, size)
    height, width = small.shape[:2]
    canvas = np.zeros((size, size, 3), np.float32)
    canvas[:height, :width] = (small.astype(np.float32) / 255 - MEAN) / STD
    return canvas.transpose(2, 0, 1), (height, width)


def augmentation(size):
    """Variation expected from a camera on a moving child: tilt, blur, glare, shade and distance."""
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.35, 1.0), ratio=(0.75, 1.33), p=1.0),
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-20, 20), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                 fill=0, fill_mask=IGNORE, p=0.6),
        A.Perspective(scale=(0.02, 0.08), fill=0, fill_mask=IGNORE, p=0.3),
        A.OneOf([A.MotionBlur(blur_limit=(3, 15)), A.GaussianBlur(blur_limit=(3, 7))], p=0.35),
        A.OneOf([A.RandomBrightnessContrast(0.35, 0.35), A.RandomGamma((50, 170))], p=0.6),
        A.HueSaturationValue(12, 30, 15, p=0.4),
        A.RandomShadow(p=0.2),
        A.RandomSunFlare(src_radius=120, p=0.1),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.25),
        A.ImageCompression(quality_range=(40, 95), p=0.3),
    ])


class WaterDataset(Dataset):
    def __init__(self, pairs, size, train=False):
        self.pairs, self.size = pairs, size
        self.augment = augmentation(size) if train else None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        image, mask = read_image(pair.image), read_mask(pair.mask)
        if self.augment:
            out = self.augment(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        tensor, (height, width) = to_input(image, self.size)
        label = np.full((self.size, self.size), IGNORE, np.uint8)
        label[:height, :width] = letterbox(mask, self.size, cv2.INTER_NEAREST)
        return torch.from_numpy(tensor), torch.from_numpy(label)
