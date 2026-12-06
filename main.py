#!/usr/bin/env python3
"""Starter runner for the blind denoising Extension.

Students should replace only ``denoise_image`` (and add their own helpers).
The submitted program must produce one grayscale PNG with the same filename and
dimensions as every input image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, uniform_filter


def denoise_image(noisy: np.ndarray) -> np.ndarray:
    """Example baseline. Replace this function with an adaptive method.

    This simple detector estimates the proportion of extreme pixels. It uses a
    3x3 median filter when impulse noise appears likely and a 3x3 arithmetic
    mean otherwise. Students are expected to improve its detection, selection,
    window sizing, local adaptation, or combination strategy.
    """
    extreme_fraction = np.mean((noisy <= 5) | (noisy >= 250))
    if extreme_fraction > 0.02:
        restored = median_filter(noisy, size=3, mode="reflect")
    else:
        restored = uniform_filter(noisy.astype(np.float32), size=3, mode="reflect")
    return np.rint(np.clip(restored, 0, 255)).astype(np.uint8)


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
