"""Build an independent, balanced NCCD-PF holdout from its published paired masks."""

import argparse
import io
import json
import random
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATASET_ID = "nccd-pf-8215100-seed42-120x2"


def prepare(external: Path, crack_seg: Path, output: Path) -> None:
    with ZipFile(crack_seg) as dataset:
        # Use the whole original source, not just the selected training patches,
        # for the exact encoded-byte overlap check.
        seen = {
            sha256(dataset.read(name)).hexdigest()
            for name in dataset.namelist()
            if name.startswith("images/") and name.lower().endswith(".jpg")
        }
    manifest = []
    counts = {True: 0, False: 0}
    with ZipFile(external) as dataset:
        members = set(dataset.namelist())
        prefix = "NCCD-PF_Dataset/Dataset_for_semantic_segmentation/"
        images = sorted(
            name
            for name in members
            if name.startswith(prefix + "Images/image_") and name.endswith(".jpg")
        )
        random.Random(42).shuffle(images)

        img_dir = output / "images/test"
        label_dir = output / "labels/test"
        for directory in (img_dir, label_dir):
            directory.mkdir(parents=True, exist_ok=True)
            if any(directory.iterdir()):
                raise ValueError(f"Output directory must be empty: {directory}")

        for name in images:
            stem = Path(name).stem
            mask_name = prefix + "Masks/mask_" + stem.removeprefix("image_") + ".png"
            if mask_name not in members:
                continue
            mask = np.asarray(Image.open(io.BytesIO(dataset.read(mask_name))).convert("L"))
            yy, xx = np.nonzero(mask)
            positive = bool(len(xx))
            if counts[positive] == 120:
                continue
            blob = dataset.read(name)
            digest = sha256(blob).hexdigest()
            if digest in seen:
                continue
            with Image.open(io.BytesIO(blob)) as image:
                if image.size != (mask.shape[1], mask.shape[0]):
                    raise ValueError(f"Mask dimensions do not match {name}")
            if positive:
                h, w = mask.shape
                x1, x2 = int(xx.min()), int(xx.max()) + 1
                y1, y2 = int(yy.min()), int(yy.max()) + 1
                coords = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
                label = "0 " + " ".join(f"{value:.8f}" for value in coords) + "\n"
            else:
                label = ""
            (img_dir / f"{stem}.jpg").write_bytes(blob)
            (label_dir / f"{stem}.txt").write_text(label)
            manifest.append({"image": name, "mask": mask_name, "sha256": digest, "crack": positive})
            seen.add(digest)
            counts[positive] += 1
            if sum(counts.values()) == 240:
                break

    if counts != {True: 120, False: 120}:
        raise ValueError(f"Incomplete holdout: {counts}")
    (output / "manifest.json").write_text(
        json.dumps(
            {"dataset_id": DATASET_ID, "samples": manifest},
            indent=2,
        )
        + "\n"
    )
    print(f"{DATASET_ID}: 120 positive masks, 120 empty masks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nccd_archive", type=Path)
    parser.add_argument("crack_seg_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.nccd_archive, args.crack_seg_archive, args.output)
