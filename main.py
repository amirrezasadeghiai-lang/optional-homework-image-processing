#!/usr/bin/env python3
"""Blind classical single-image denoising entry point.

Processes every grayscale PNG in ``--input-dir`` independently and writes one
8-bit grayscale PNG with matching filename and dimensions to ``--output-dir``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from denoiser import denoise_image_with_info


def denoise_image(noisy: np.ndarray) -> np.ndarray:
    """Blindly denoise a single 2D grayscale uint8 image using classical filters."""
    restored, _, _ = denoise_image_with_info(noisy)
    return restored


def run(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(input_dir.glob("*.png"))
    if not input_paths:
        raise SystemExit(f"No PNG images found in {input_dir}")

    for input_path in input_paths:
        with Image.open(input_path) as image:
            noisy = np.asarray(image.convert("L"))
        restored = denoise_image(noisy)
        if restored.shape != noisy.shape:
            raise ValueError(f"Shape changed for {input_path.name}")
        Image.fromarray(restored.astype(np.uint8), mode="L").save(
            output_dir / input_path.name
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
