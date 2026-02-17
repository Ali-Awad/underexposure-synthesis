#!/usr/bin/env python3
"""
extract_underexposed.py

Recursively scans a folder for images, detects *underexposed* ones, and saves
copies to a single output directory in a (possibly) different format.

Detection methods (choose one with --method):
  - mean:        underexposed if mean luminance < --mean-thresh
  - percentile:  underexposed if luminance P(--pct) < --pct-thresh
  - dark_ratio:  underexposed if fraction of pixels below --dark-level exceeds --ratio-thresh

Defaults are conservative, but you should tune thresholds to your data.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

try:
    from PIL import Image, ExifTags, ImageOps
except Exception as e:
    print("Error: Pillow is required. Install with: pip install pillow", file=sys.stderr)
    raise

# ------------- Utilities -------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}

def iter_images(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p

def read_image_for_luma(path: Path) -> np.ndarray:
    """Load image and return luminance array in [0,255] as float32."""
    with Image.open(path) as im:
        # Handle orientation from EXIF if present to avoid unintended rotations in analysis
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass

        # Convert to RGB for consistent luma calculation
        im = im.convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        # Rec. 709 luma
        luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        return luma

def is_underexposed(
    luma: np.ndarray,
    method: str,
    mean_thresh: float,
    pct: float,
    pct_thresh: float,
    dark_level: float,
    ratio_thresh: float,
) -> bool:
    if method == "mean":
        return float(luma.mean()) < mean_thresh
    elif method == "percentile":
        p = float(np.percentile(luma, pct))
        return p < pct_thresh
    elif method == "dark_ratio":
        ratio = float((luma < dark_level).mean())
        return ratio > ratio_thresh
    else:
        raise ValueError(f"Unknown method: {method}")

def safe_out_name(src: Path, out_format: str) -> str:
    """
    Build a filename that avoids collisions when flattening subdirectories.
    Use a short hash + original stem.
    """
    rel = str(src.as_posix())
    h = hashlib.blake2b(rel.encode("utf-8"), digest_size=6).hexdigest()
    stem = src.stem
    return f"{stem}_{h}.{out_format.lower().lstrip('.')}"

def save_converted(src: Path, dst_dir: Path, out_format: str, quality: int = 95) -> Tuple[bool, str]:
    """Save source image to dst_dir with new format. Returns (ok, reason_or_path)."""
    out_name = safe_out_name(src, out_format)
    out_path = dst_dir / out_name

    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)
            # Convert modes incompatible with some formats
            if out_format.lower() in {"jpg", "jpeg"}:
                im = im.convert("RGB")
                im.save(out_path, format="JPEG", quality=quality, optimize=True, progressive=True)
            elif out_format.lower() == "png":
                im.save(out_path, format="PNG", optimize=True)
            elif out_format.lower() == "webp":
                im.save(out_path, format="WEBP", quality=quality, method=6)
            elif out_format.lower() in {"tif", "tiff"}:
                im.save(out_path, format="TIFF", compression="tiff_lzw")
            else:
                # Let Pillow infer format
                im.save(out_path)
        return True, str(out_path)
    except Exception as e:
        return False, f"Failed to save {out_path.name}: {e}"

# ------------- Main CLI -------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract underexposed images into a single folder, converting format."
    )
    p.add_argument("src_dir", type=Path, help="Root directory to scan (recursively).")
    p.add_argument("out_dir", type=Path, help="Output directory (all files flattened here).")
    p.add_argument("--out-format", default="jpg", help="Output format: jpg|png|webp|tiff ... (default: jpg)")
    p.add_argument("--method", choices=["mean", "percentile", "dark_ratio"], default="mean",
                   help="Underexposure detection method.")
    # Thresholds
    p.add_argument("--mean-thresh", type=float, default=40.0,
                   help="Mean luma threshold (0-255). Used with --method mean.")
    p.add_argument("--pct", type=float, default=10.0,
                   help="Percentile to compute (0-100). Used with --method percentile.")
    p.add_argument("--pct-thresh", type=float, default=30.0,
                   help="Percentile luma threshold (0-255). Used with --method percentile.")
    p.add_argument("--dark-level", type=float, default=50.0,
                   help="A pixel is 'dark' if luma < this level (0-255). Used with --method dark_ratio.")
    p.add_argument("--ratio-thresh", type=float, default=0.6,
                   help="Underexposed if dark pixel ratio > this (0-1). Used with --method dark_ratio.")
    p.add_argument("--quality", type=int, default=90, help="Quality for lossy formats (JPEG/WEBP).")
    p.add_argument("--dry-run", action="store_true", help="Only list which images would be copied.")
    p.add_argument("--extensions", nargs="*", default=None,
                   help="Optional list of extensions to include (e.g. --extensions .jpg .png).")
    p.add_argument("--max-workers", type=int, default=16,
                   help="(Advanced) Use basic multiprocessing with N workers. 0 = no multiprocessing.")
    return p.parse_args()

def process_one(path: Path, args) -> Tuple[Path, bool, str]:
    try:
        luma = read_image_for_luma(path)
        under = is_underexposed(
            luma,
            method=args.method,
            mean_thresh=args.mean_thresh,
            pct=args.pct,
            pct_thresh=args.pct_thresh,
            dark_level=args.dark_level,
            ratio_thresh=args.ratio_thresh,
        )
        if not under:
            return path, False, "not underexposed"

        if args.dry_run:
            return path, True, "dry-run"
        ok, msg = save_converted(path, args.out_dir, args.out_format, quality=args.quality)
        return path, ok, msg
    except Exception as e:
        return path, False, f"error: {e}"

def main():
    args = parse_args()
    src_dir: Path = args.src_dir
    out_dir: Path = args.out_dir

    if args.extensions:
        global IMAGE_EXTS
        IMAGE_EXTS = set(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in args.extensions)

    if not src_dir.exists():
        print(f"Error: src_dir does not exist: {src_dir}", file=sys.stderr)
        sys.exit(2)

    out_dir.mkdir(parents=True, exist_ok=True)

    paths = list(iter_images(src_dir))
    if not paths:
        print("No images found.")
        return

    # Optional multiprocessing for CPU-bound luminance checks
    if args.max_workers and args.max_workers > 0:
        from multiprocessing import Pool
        from functools import partial
        with Pool(processes=args.max_workers) as pool:
            for i, (p, ok, msg) in enumerate(pool.imap_unordered(partial(process_one, args=args), paths), 1):
                status = "OK" if ok else "SKIP"
                print(f"[{i:06d}] {status} - {p} -> {msg}")
    else:
        for i, p in enumerate(paths, 1):
            path, ok, msg = process_one(p, args)
            status = "OK" if ok else "SKIP"
            print(f"[{i:06d}] {status} - {path} -> {msg}")

if __name__ == "__main__":
    main()
