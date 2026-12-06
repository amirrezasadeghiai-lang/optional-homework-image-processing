#!/usr/bin/env python3
"""PSNR utilities for the denoising assignment."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64)


def mse(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None) -> float:
    if reference.shape != estimate.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} versus {estimate.shape}")
    squared_error = (reference - estimate) ** 2
    if mask is not None:
        if mask.shape != reference.shape:
            raise ValueError("Mask shape does not match the images")
        selected = squared_error[mask > 0]
        if selected.size == 0:
            raise ValueError("Mask contains no selected pixels")
        return float(np.mean(selected))
    return float(np.mean(squared_error))


def psnr(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None) -> float:
    error = mse(reference, estimate, mask)
    if error == 0:
        return math.inf
    return 10.0 * math.log10((255.0**2) / error)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("estimate", type=Path)
    parser.add_argument("--mask", type=Path)
    args = parser.parse_args()

    reference = read_gray(args.reference)
    estimate = read_gray(args.estimate)
    mask = read_gray(args.mask) if args.mask else None
    print(f"PSNR = {psnr(reference, estimate, mask):.6f} dB")


if __name__ == "__main__":
    main()
