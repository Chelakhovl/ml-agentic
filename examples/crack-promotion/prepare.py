from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

def prepare(archive: Path, target: Path) -> None:
    """Keep official splits and one variant per filename group/exact image."""
    rng = random.Random(42)
    image_digests: set[str] = set()
    original_names: set[str] = set()
    manifest = {}
    with ZipFile(archive) as dataset:
        members = set(dataset.namelist())
        # Give held-out groups priority if source filename groups cross splits.
        for split, limit in (("test", None), ("val", 128), ("train", 448)):
            files = sorted(name for name in members
                           if name.startswith(f"images/{split}/") and name.endswith(".jpg"))
            rng.shuffle(files)
            picked = []
            for name in files:
                source_name = Path(name).name.split(".rf.", 1)[0]
                blob = dataset.read(name)
                digest = sha256(blob).hexdigest()
                if source_name in original_names or digest in image_digests:
                    continue
                label_name = name.replace("images/", "labels/", 1).removesuffix(".jpg") + ".txt"
                if label_name not in members:
                    continue
                lines = []
                for line in dataset.read(label_name).decode().splitlines():
                    fields = line.split()
                    if not fields:
                        continue
                    if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 != 1:
                        raise ValueError(f"Unexpected polygon in {label_name}")
                    points = [min(1.0, max(0.0, float(value))) for value in fields[1:]]
                    xs, ys = points[::2], points[1::2]
                    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
                    if xmax <= xmin or ymax <= ymin:
                        continue
                    lines.append("0 " + " ".join(f"{v:.8f}" for v in [
                        (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin
                    ]))
                (target / name).parent.mkdir(exist_ok=True, parents=True)
                (target / label_name).parent.mkdir(exist_ok=True, parents=True)
                (target / name).write_bytes(blob)
                (target / label_name).write_text("\n".join(lines) + ("\n" if lines else ""))
                picked.append({"image": name, "sha256": digest, "instances": len(lines)})
                original_names.add(source_name)
                image_digests.add(digest)
                if limit is not None and len(picked) == limit:
                    break
            manifest[split] = picked

    for filename, validation in (("train.yaml", "val"), ("holdout.yaml", "test")):
        (target / filename).write_text(
            f"path: {json.dumps(str(target))}\ntrain: images/train\n"
            f"val: images/{validation}\ntest: images/test\nnames: {{0: crack}}\n"
        )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for split, records in manifest.items():
        print(f"{split}: {len(records)} images, {sum(r['instances'] for r in records)} boxes")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: prepare.py crack-seg.zip output-directory")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
