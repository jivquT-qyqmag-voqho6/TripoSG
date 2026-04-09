# -*- coding: utf-8 -*-
"""
batch_inference.py
Process an entire directory of images with TripoSG in a single run.

Usage:
    python -m scripts.batch_inference \
        --input-dir ./images/ \
        --output-dir ./meshes/ \
        --faces 5000 \
        --pattern "*.png"

Models are loaded once and reused across all images, making this much more
efficient than calling inference_triposg.py once per image.
"""

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference_triposg import run_triposg, load_models

log = logging.getLogger("triposg.batch")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_OUT = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}


def collect_images(input_dir: str, pattern: str = "*") -> List[Path]:
    """Collect all image files from input_dir matching pattern."""
    base = Path(input_dir)
    if not base.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    all_files: List[Path] = []
    for ext in IMAGE_EXTS:
        all_files.extend(base.glob(f"{pattern}{ext}"))
        all_files.extend(base.glob(f"{pattern}{ext.upper()}"))

    # deduplicate and sort
    return sorted(set(all_files))


def batch_inference(
    input_dir: str,
    output_dir: str,
    pattern: str = "*",
    output_format: str = "glb",
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.0,
    faces: int = -1,
    triposg_weights: str = "pretrained_weights/TripoSG",
    rmbg_weights: str = "pretrained_weights/RMBG-1.4",
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    skip_existing: bool = True,
    save_manifest: bool = True,
    download: bool = True,
) -> dict:
    """
    Run TripoSG on every image in *input_dir*.

    Returns a manifest dict with per-image results.
    """
    images = collect_images(input_dir, pattern)
    if not images:
        log.warning(f"No images found in {input_dir!r} matching pattern {pattern!r}")
        return {}

    log.info(f"Found {len(images)} image(s) to process.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = output_format if output_format.startswith(".") else f".{output_format}"
    if ext not in SUPPORTED_OUT:
        raise ValueError(f"Unsupported output format: {ext}")

    # ── load models once ───────────────────────────────────────────────────
    log.info("Loading models …")
    pipe, rmbg_net = load_models(
        triposg_weights_dir=triposg_weights,
        rmbg_weights_dir=rmbg_weights,
        device=device,
        dtype=dtype,
        download=download,
    )

    # ── process each image ─────────────────────────────────────────────────
    manifest = {}
    t_total = time.perf_counter()

    for idx, img_path in enumerate(images, 1):
        out_path = out_dir / (img_path.stem + ext)
        entry = {
            "input": str(img_path),
            "output": str(out_path),
            "status": "pending",
            "elapsed": None,
            "vertices": None,
            "faces": None,
        }

        if skip_existing and out_path.exists():
            log.info(f"[{idx}/{len(images)}] Skipping (output exists): {img_path.name}")
            entry["status"] = "skipped"
            manifest[img_path.stem] = entry
            continue

        log.info(f"[{idx}/{len(images)}] Processing: {img_path.name}")
        t0 = time.perf_counter()

        try:
            mesh = run_triposg(
                pipe=pipe,
                image_input=str(img_path),
                rmbg_net=rmbg_net,
                seed=seed,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                faces=faces,
            )
            mesh.export(str(out_path))
            elapsed = time.perf_counter() - t0
            entry.update({
                "status": "ok",
                "elapsed": round(elapsed, 2),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
            })
            log.info(f"  ✓ Saved to {out_path}  ({elapsed:.1f}s)")

        except Exception as exc:
            elapsed = time.perf_counter() - t0
            entry.update({"status": "error", "error": str(exc), "elapsed": round(elapsed, 2)})
            log.error(f"  ✗ Failed on {img_path.name}: {exc}")

        manifest[img_path.stem] = entry

    total_elapsed = time.perf_counter() - t_total
    ok_count = sum(1 for v in manifest.values() if v["status"] == "ok")
    err_count = sum(1 for v in manifest.values() if v["status"] == "error")
    log.info(
        f"\nBatch complete in {total_elapsed:.1f}s  —  "
        f"{ok_count} succeeded  {err_count} failed  "
        f"{len(images) - ok_count - err_count} skipped"
    )

    # ── write manifest ─────────────────────────────────────────────────────
    if save_manifest:
        manifest_path = out_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        log.info(f"Manifest saved to {manifest_path}")

    return manifest


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="TripoSG batch inference: process a folder of images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input-dir", type=str, required=True,
                   help="Directory containing input images.")
    p.add_argument("--output-dir", type=str, required=True,
                   help="Directory to save generated meshes.")
    p.add_argument("--pattern", type=str, default="*",
                   help="Glob pattern to filter images (e.g. 'cat_*').")
    p.add_argument("--output-format", type=str, default="glb",
                   help="Output mesh format (glb, obj, stl, ply, off).")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--guidance-scale", type=float, default=7.0)
    p.add_argument("--faces", type=int, default=-1,
                   help="Face count after simplification. -1 = no limit.")

    p.add_argument("--triposg-weights", type=str, default="pretrained_weights/TripoSG")
    p.add_argument("--rmbg-weights", type=str, default="pretrained_weights/RMBG-1.4")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--no-skip-existing", action="store_true",
                   help="Re-process images even if the output already exists.")
    p.add_argument("--no-manifest", action="store_true",
                   help="Do not write a manifest.json.")
    p.add_argument("--verbose", action="store_true")

    args = p.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    batch_inference(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        pattern=args.pattern,
        output_format=args.output_format,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        faces=args.faces,
        triposg_weights=args.triposg_weights,
        rmbg_weights=args.rmbg_weights,
        device=args.device,
        dtype=torch.float32 if args.fp32 else torch.float16,
        skip_existing=not args.no_skip_existing,
        save_manifest=not args.no_manifest,
        download=not args.no_download,
    )
