"""Create a tiny deterministic image dataset for smoke-testing audit_and_split.py."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for label, color in (("class_a", (255, 20, 20)), ("class_b", (20, 20, 255)), ("class_c", (20, 255, 20))):
        directory = args.output_dir / label
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(10):
            image = Image.new("RGB", (64 + index, 64 + index), tuple((channel + index) % 256 for channel in color))
            image.save(directory / f"{label}_{index:02d}.png")


if __name__ == "__main__":
    main()
