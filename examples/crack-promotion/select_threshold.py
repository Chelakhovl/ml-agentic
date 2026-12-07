"""Choose the fewest misses under a fixed false-positive budget on calibration."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--max-false-positives-per-image", type=float, default=1.0)
    args = parser.parse_args()
    rows = json.loads(args.sweep.read_text())
    eligible = [
        row
        for row in rows
        if row["false_positives"] / row["images"] <= args.max_false_positives_per_image
    ]
    if not eligible:
        raise SystemExit("No tested threshold fits the false-positive budget.")
    best = min(
        eligible,
        key=lambda r: (r["missed_defects"], r["false_positives"], -r["confidence"]),
    )
    print(best["confidence"])


if __name__ == "__main__":
    main()
