# -*- coding: utf-8 -*-
"""
inference_triposg_scribble.py
Scribble + text-prompt → 3D mesh inference using the CFG-distilled TripoSG-scribble model.

Usage:
    python -m scripts.inference_triposg_scribble \
        --image-input sketch.png \
        --prompt "a cat with wings" \
        [options]
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline

try:
    from omegaconf import OmegaConf
    _OMEGACONF_AVAILABLE = True
except ImportError:
    _OMEGACONF_AVAILABLE = False

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("triposg.scribble")

SUPPORTED_FORMATS = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".3mf"}


# ─────────────────────────────────────────────────────────────────────────────
# Core inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_triposg_scribble(
    pipe: Any,
    image_input: Union[str, Image.Image],
    prompt: str,
    seed: int = 42,
    num_inference_steps: int = 16,
    scribble_confidence: float = 0.4,
    prompt_confidence: float = 1.0,
    use_flash_decoder: bool = False,
    dense_octree_depth: int = 8,
    hierarchical_octree_depth: int = 8,
) -> trimesh.Trimesh:
    """
    Run TripoSG-scribble inference.

    Args:
        pipe:                     Loaded TripoSGScribblePipeline.
        image_input:              Path to scribble image, or a PIL Image.
        prompt:                   Text description of the desired 3D shape.
        seed:                     RNG seed for reproducibility.
        num_inference_steps:      Sampling steps. 16 is fast and usually sufficient.
        scribble_confidence:      0–1. How strongly the scribble guides shape.
                                  0.3–0.5 recommended for hand-drawn sketches.
        prompt_confidence:        0–1. How strongly the text prompt guides shape.
        use_flash_decoder:        Enable flash VAE decoder (faster but has edge
                                  artifacts with this model — disabled by default).
        dense_octree_depth:       Coarse octree resolution (default 8 = 256³).
        hierarchical_octree_depth: Fine octree resolution (default 8 = 256³).

    Returns:
        trimesh.Trimesh
    """
    t0 = time.perf_counter()

    # ── load / validate image ────────────────────────────────────────────────
    if isinstance(image_input, str):
        if not os.path.isfile(image_input):
            raise FileNotFoundError(f"Image not found: {image_input}")
        img_pil = Image.open(image_input).convert("RGB")
        log.info(f"Loaded scribble image: {image_input}  size={img_pil.size}")
    else:
        img_pil = image_input.convert("RGB")
        log.info(f"Using provided PIL image  size={img_pil.size}")

    # ── diffusion sampling ───────────────────────────────────────────────────
    log.info(
        f"Running scribble inference  steps={num_inference_steps}  "
        f"scribble_conf={scribble_confidence}  prompt_conf={prompt_confidence}  "
        f"seed={seed}  prompt='{prompt}'"
    )

    outputs = pipe(
        image=img_pil,
        prompt=prompt,
        generator=torch.Generator(device=pipe.device).manual_seed(seed),
        num_inference_steps=num_inference_steps,
        guidance_scale=0,  # CFG-distilled model: no classifier-free guidance needed
        attention_kwargs={
            "cross_attention_scale": prompt_confidence,
            "cross_attention_2_scale": scribble_confidence,
        },
        use_flash_decoder=use_flash_decoder,
        dense_octree_depth=dense_octree_depth,
        hierarchical_octree_depth=hierarchical_octree_depth,
    ).samples[0]

    # ── build mesh ───────────────────────────────────────────────────────────
    mesh = trimesh.Trimesh(
        vertices=outputs[0].astype(np.float32),
        faces=np.ascontiguousarray(outputs[1]),
    )

    elapsed = time.perf_counter() - t0
    log.info(
        f"Scribble inference complete in {elapsed:.1f}s  "
        f"vertices={len(mesh.vertices):,}  faces={len(mesh.faces):,}  "
        f"watertight={mesh.is_watertight}"
    )
    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TripoSG-scribble: sketch + text → 3D mesh",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # inputs
    p.add_argument("--image-input", type=str, required=True,
                   help="Path to the scribble / sketch image.")
    p.add_argument("--prompt", type=str, required=True,
                   help="Text description of the desired shape.")

    # output
    p.add_argument("--output-path", type=str, default="./output.glb",
                   help="Save path for the generated mesh.")
    p.add_argument("--output-format", type=str, default=None,
                   help="Override output format (glb, obj, stl, ply, etc.).")

    # generation
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-inference-steps", type=int, default=16)
    p.add_argument("--scribble-conf", type=float, default=0.4,
                   help="Scribble conditioning strength (0–1). "
                        "0.3–0.5 recommended for hand-drawn sketches.")
    p.add_argument("--prompt-conf", type=float, default=1.0,
                   help="Text prompt conditioning strength (0–1).")
    p.add_argument("--flash-decoder", action="store_true",
                   help="Enable flash VAE decoder (faster but has boundary artifacts).")
    p.add_argument("--dense-octree-depth", type=int, default=8,
                   help="Coarse octree depth (8 = 256 resolution, faster).")
    p.add_argument("--hierarchical-octree-depth", type=int, default=8,
                   help="Fine octree depth (increase for higher mesh detail).")

    # model
    p.add_argument("--weights-dir", type=str,
                   default="pretrained_weights/TripoSG-scribble")
    p.add_argument("--no-download", action="store_true",
                   help="Skip automatic weight download.")

    # misc
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--fp32", action="store_true",
                   help="Use float32 instead of float16.")
    p.add_argument("--verbose", action="store_true")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    dtype = torch.float32 if args.fp32 else torch.float16

    # ── resolve output path ──────────────────────────────────────────────────
    output_path = args.output_path
    if args.output_format:
        ext = args.output_format if args.output_format.startswith(".") else f".{args.output_format}"
        output_path = str(Path(output_path).with_suffix(ext))

    suffix = Path(output_path).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        log.error(f"Unsupported format '{suffix}'. Choose from: {sorted(SUPPORTED_FORMATS)}")
        sys.exit(1)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # ── download / load model ────────────────────────────────────────────────
    if not args.no_download:
        log.info("Checking / downloading TripoSG-scribble weights …")
        snapshot_download(
            repo_id="VAST-AI/TripoSG-scribble",
            local_dir=args.weights_dir,
        )

    log.info("Loading TripoSG-scribble pipeline …")
    pipe: TripoSGScribblePipeline = (
        TripoSGScribblePipeline.from_pretrained(args.weights_dir).to(args.device, dtype)
    )

    # ── run inference ────────────────────────────────────────────────────────
    mesh = run_triposg_scribble(
        pipe=pipe,
        image_input=args.image_input,
        prompt=args.prompt,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        scribble_confidence=args.scribble_conf,
        prompt_confidence=args.prompt_conf,
        use_flash_decoder=args.flash_decoder,
        dense_octree_depth=args.dense_octree_depth,
        hierarchical_octree_depth=args.hierarchical_octree_depth,
    )

    # ── export ───────────────────────────────────────────────────────────────
    log.info(f"Exporting mesh to {output_path} …")
    mesh.export(output_path)
    log.info(f"✓ Saved to {output_path}")
