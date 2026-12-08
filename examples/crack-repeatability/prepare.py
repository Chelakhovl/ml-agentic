"""Prepare disjoint NCCD-PF train/dev and never-tuned UK masonry stress sets."""

from __future__ import annotations

import argparse
import io
import json
import random
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image

_NCCD_PREFIX = "NCCD-PF_Dataset/Dataset_for_semantic_segmentation/"
_COUNTS = {"train": 110, "val": 36}
_TILES_PER_CLASS = 20
_PREVIEW_SIZE = 768
_TILE_SIZE = 384


def _label(mask: np.ndarray) -> str:
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return ""
    height, width = mask.shape
    x1, x2, y1, y2 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    box = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
    return "0 " + " ".join(f"{coordinate:.8f}" for coordinate in box) + "\n"


def _mask(blob: bytes, preview: int | None = None) -> np.ndarray:
    with Image.open(io.BytesIO(blob)) as image:
        mask = image.convert("L")
        if preview:
            mask = mask.resize((preview, preview), Image.Resampling.NEAREST)
        return np.asarray(mask) > 127


def _write(root: Path, split: str, stem: str, image: bytes, text: str, suffix: str) -> str:
    for kind in ("images", "labels"):
        (root / kind / split).mkdir(parents=True, exist_ok=True)
    (root / "images" / split / f"{stem}.{suffix}").write_bytes(image)
    (root / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")
    return sha256(image).hexdigest()


def prepare_nccd(archive: Path, data: Path, dev: Path) -> None:
    counts = {(split, positive): 0 for split in _COUNTS for positive in (False, True)}
    rows: list[dict] = []
    seen: set[str] = set()
    with ZipFile(archive) as source:
        names = set(source.namelist())
        images = sorted(
            n for n in names if n.startswith(_NCCD_PREFIX + "Images/image_") and n.endswith(".jpg")
        )
        random.Random(42).shuffle(images)
        for n in images:
            number = int(Path(n).stem.rsplit("_", 1)[-1])
            # Original scene IDs are not supplied. Separate contiguous ID blocks rather
            # than adjacent tiles row-by-row. Development is *not* our final external set.
            split = "val" if (number // 100) % 5 == 4 else "train"
            mask_name = f"{_NCCD_PREFIX}Masks/mask_{number}.png"
            if mask_name not in names:
                continue
            mask = _mask(source.read(mask_name))
            label = _label(mask)
            positive = bool(label)
            if counts[(split, positive)] >= _COUNTS[split]:
                continue
            blob = source.read(n)
            digest = sha256(blob).hexdigest()
            if digest in seen:
                continue
            with Image.open(io.BytesIO(blob)) as photo:
                if photo.size != mask.shape[::-1]:
                    raise ValueError(f"Image and mask dimensions do not match: {n}")
            seen.add(digest)
            stem = f"nccd_{number}"
            _write(data, split, stem, blob, label, "jpg")
            if split == "val":
                _write(dev, "test", stem, blob, label, "jpg")
            rows.append({"image": n, "mask": mask_name, "split": split, "sha256": digest})
            counts[(split, positive)] += 1
            if all(count == _COUNTS[split] for (split, _), count in counts.items()):
                break
    if len(rows) != 2 * sum(_COUNTS.values()):
        raise ValueError(f"Insufficient examples: {counts}")
    (data / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(data.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "crack"},
            }
        ),
        encoding="utf-8",
    )
    (data / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def masonry_plan(masks: Path) -> list[dict]:
    """Choose tiles once, using only masks and a fixed seed, before observing predictions."""
    rng = random.Random(91)
    plan: list[dict] = []
    counts = {False: 0, True: 0}
    with ZipFile(masks) as source:
        files = sorted(n for n in source.namelist() if n.endswith("_mask.png"))
        rng.shuffle(files)
        for i, name in enumerate(files):
            mask = _mask(source.read(name), _PREVIEW_SIZE)
            crops = [(x, y) for x in (0, 192, 384) for y in (0, 192, 384)]
            rng.shuffle(crops)
            # Alternate strata to avoid using all easy-to-find clean crops first.
            for positive in (i % 2 == 0, i % 2 != 0):
                if counts[positive] >= _TILES_PER_CLASS:
                    continue
                for x, y in crops:
                    tile = mask[y : y + _TILE_SIZE, x : x + _TILE_SIZE]
                    pixels = int(tile.sum())
                    if (positive and pixels >= 16) or (not positive and pixels == 0):
                        image = Path(name).name.replace("_mask.png", ".jpg")
                        plan.append(
                            {
                                "mask": name,
                                "image": image,
                                "x": x,
                                "y": y,
                                "positive": positive,
                                "pixels": pixels,
                            }
                        )
                        counts[positive] += 1
                        break
                else:
                    continue
                break
            if counts == {False: _TILES_PER_CLASS, True: _TILES_PER_CLASS}:
                break
    if counts != {False: _TILES_PER_CLASS, True: _TILES_PER_CLASS}:
        raise ValueError(f"Insufficient disjoint masonry tiles: {counts}")
    return plan


def prepare_masonry(images: Path, masks: Path, data: Path, plan: list[dict]) -> None:
    rendered = []
    with ZipFile(images) as photos, ZipFile(masks) as annotations:
        names = {Path(n).name: n for n in photos.namelist() if n.lower().endswith(".jpg")}
        for row in plan:
            photo_name, mask_name = names[row["image"]], row["mask"]
            x, y = row["x"], row["y"]
            xyxy = (x, y, x + _TILE_SIZE, y + _TILE_SIZE)
            with Image.open(io.BytesIO(photos.read(photo_name))) as image:
                rgb = image.convert("RGB").resize(
                    (_PREVIEW_SIZE, _PREVIEW_SIZE),
                    Image.Resampling.BILINEAR,
                )
                buffer = io.BytesIO()
                rgb.crop(xyxy).save(buffer, format="PNG")
            mask = _mask(annotations.read(mask_name), _PREVIEW_SIZE)
            label = _label(mask[y : y + _TILE_SIZE, x : x + _TILE_SIZE])
            digest = _write(data, "test", Path(photo_name).stem, buffer.getvalue(), label, "png")
            rendered.append({**row, "sha256": digest})
    if len({row["sha256"] for row in rendered}) != len(rendered):
        raise ValueError("Duplicate masonry images selected.")
    (data / "manifest.json").write_text(json.dumps(rendered, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    ops = parser.add_subparsers(dest="mode", required=True)
    nccd = ops.add_parser("nccd")
    for arg in ("archive", "training", "development"):
        nccd.add_argument(arg, type=Path)
    masonry = ops.add_parser("masonry")
    masonry.add_argument("masks", type=Path)
    masonry.add_argument("plan", type=Path)
    masonry.add_argument("--images", type=Path)
    masonry.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "nccd":
        prepare_nccd(args.archive, args.training, args.development)
    else:
        plan = masonry_plan(args.masks)
        args.plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        if args.images is not None:
            if args.output is None:
                parser.error("--images requires --output")
            prepare_masonry(args.images, args.masks, args.output, plan)


if __name__ == "__main__":
    main()
