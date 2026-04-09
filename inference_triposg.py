# -*- coding: utf-8 -*-
"""
inference_triposg.py
Single-image → 3D mesh inference for TripoSG.

Usage:
    python -m scripts.inference_triposg --image-input <path> [options]

See --help for full argument list.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

# ── allow running as a script from the repo root ─────────────────────────────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from triposg.pipelines.pipeline_triposg import TripoSGPipeline
from image_process import prepare_image
from briarmbg import BriaRMBG

try:
    import pymeshlab
    _PYMESHLAB_AVAILABLE = True
except ImportError:
    _PYMESHLAB_AVAILABLE = False

try:
    from omegaconf import OmegaConf
    _OMEGACONF_AVAILABLE = True
except ImportError:
    _OMEGACONF_AVAILABLE = False

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:
    _TQDM_AVAILABLE = False

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("triposg")

# ── supported export formats ──────────────────────────────────────────────────
SUPPORTED_FORMATS = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".3mf"}


# ─────────────────────────────────────────────────────────────────────────────
# Mesh utilities
# ─────────────────────────────────────────────────────────────────────────────

def mesh_to_pymesh(vertices: np.ndarray, faces: np.ndarray):
    """Convert numpy arrays to a pymeshlab MeshSet."""
    mesh = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(mesh)
    return ms


def pymesh_to_trimesh(ms_mesh) -> trimesh.Trimesh:
    """Convert a pymeshlab Mesh back to trimesh.Trimesh."""
    verts = ms_mesh.vertex_matrix()
    faces = ms_mesh.face_matrix()
    return trimesh.Trimesh(vertices=verts, faces=faces)


def simplify_mesh(mesh: trimesh.Trimesh, n_faces: int) -> trimesh.Trimesh:
    """
    Reduce face count using quadric edge-collapse decimation (pymeshlab).

    Args:
        mesh:    Input trimesh.Trimesh.
        n_faces: Target face count. If mesh already has ≤ n_faces, returns unchanged.

    Returns:
        Simplified trimesh.Trimesh.
    """
    if not _PYMESHLAB_AVAILABLE:
        log.warning("pymeshlab not installed — skipping simplification. "
                    "Install with: pip install pymeshlab")
        return mesh

    if mesh.faces.shape[0] <= n_faces:
        log.info(f"Mesh already has {mesh.faces.shape[0]} faces (≤ {n_faces}). "
                 "Skipping simplification.")
        return mesh

    log.info(f"Simplifying mesh: {mesh.faces.shape[0]} → {n_faces} faces …")
    ms = mesh_to_pymesh(mesh.vertices, mesh.faces)
    ms.meshing_merge_close_vertices()
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=n_faces)
    result = pymesh_to_trimesh(ms.current_mesh())
    log.info(f"Simplification complete: {result.faces.shape[0]} faces")
    return result


def validate_output_path(output_path: str) -> Path:
    """Check that the output path has a supported extension and its parent exists."""
    p = Path(output_path)
    if p.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported output format '{p.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def print_mesh_stats(mesh: trimesh.Trimesh) -> None:
    """Log basic mesh statistics."""
    log.info(
        f"Mesh stats — vertices: {len(mesh.vertices):,}  "
        f"faces: {len(mesh.faces):,}  "
        f"watertight: {mesh.is_watertight}  "
        f"bounds: {mesh.bounds.tolist()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_models(
    triposg_weights_dir: str = "pretrained_weights/TripoSG",
    rmbg_weights_dir: str = "pretrained_weights/RMBG-1.4",
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    download: bool = True,
) -> tuple:
    """
    Download (if needed) and load both TripoSG and RMBG models.

    Returns:
        (pipe, rmbg_net)
    """
    if download:
        log.info("Checking / downloading pretrained weights …")
        snapshot_download(repo_id="VAST-AI/TripoSG", local_dir=triposg_weights_dir)
        snapshot_download(repo_id="briaai/RMBG-1.4", local_dir=rmbg_weights_dir)

    log.info("Loading RMBG background-removal model …")
    rmbg_net = BriaRMBG.from_pretrained(rmbg_weights_dir).to(device)
    rmbg_net.eval()

    log.info("Loading TripoSG pipeline …")
    pipe: TripoSGPipeline = TripoSGPipeline.from_pretrained(triposg_weights_dir).to(device, dtype)

    return pipe, rmbg_net


# ─────────────────────────────────────────────────────────────────────────────
# Core inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_triposg(
    pipe: Any,
    image_input: Union[str, Image.Image],
    rmbg_net: Any,
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.0,
    faces: int = -1,
) -> trimesh.Trimesh:
    """
    Run TripoSG inference on a single image.

    Args:
        pipe:                 Loaded TripoSGPipeline.
        image_input:          Path to an image file, or a PIL Image.
        rmbg_net:             Background-removal network (BriaRMBG).
        seed:                 RNG seed for reproducibility.
        num_inference_steps:  Diffusion sampling steps (higher → better quality).
        guidance_scale:       CFG scale (higher → more faithful to input image).
        faces:                Target face count after simplification; -1 = no limit.

    Returns:
        trimesh.Trimesh with the generated mesh.
    """
    t0 = time.perf_counter()

    # ── pre-process image ────────────────────────────────────────────────────
    log.info("Pre-processing input image …")
    img_pil = prepare_image(
        image_input if isinstance(image_input, str) else image_input,
        bg_color=np.array([1.0, 1.0, 1.0]),
        rmbg_net=rmbg_net,
    )
    if img_pil is None or isinstance(img_pil, str):
        raise ValueError(f"Image pre-processing failed: {img_pil}")

    # ── diffusion sampling ───────────────────────────────────────────────────
    log.info(
        f"Running diffusion (steps={num_inference_steps}, "
        f"guidance={guidance_scale}, seed={seed}) …"
    )
    outputs = pipe(
        image=img_pil,
        generator=torch.Generator(device=pipe.device).manual_seed(seed),
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    ).samples[0]

    # ── build mesh ───────────────────────────────────────────────────────────
    mesh = trimesh.Trimesh(
        vertices=outputs[0].astype(np.float32),
        faces=np.ascontiguousarray(outputs[1]),
    )
    log.info(f"Raw mesh: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")

    # ── optional simplification ───────────────────────────────────────────────
    if faces > 0:
        mesh = simplify_mesh(mesh, faces)

    elapsed = time.perf_counter() - t0
    log.info(f"Inference complete in {elapsed:.1f}s")
    print_mesh_stats(mesh)

    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[str]) -> Dict:
    """Load a YAML/JSON config and return as a plain dict."""
    if config_path is None:
        return {}
    if not _OMEGACONF_AVAILABLE:
        log.warning("omegaconf not installed; ignoring --config.")
        return {}
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TripoSG: Single-image to 3D mesh generation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image-input", type=str, required=True,
                   help="Path to the input image.")
    p.add_argument("--output-path", type=str, default="./output.glb",
                   help="Where to save the generated mesh.")
    p.add_argument("--output-format", type=str, default=None,
                   help="Override output format (glb, obj, stl, ply, etc.). "
                        "Defaults to extension of --output-path.")

    # generation
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-inference-steps", type=int, default=50)
    p.add_argument("--guidance-scale", type=float, default=7.0)
    p.add_argument("--faces", type=int, default=-1,
                   help="Target face count for simplification. -1 = no limit.")

    # model weights
    p.add_argument("--triposg-weights", type=str,
                   default="pretrained_weights/TripoSG")
    p.add_argument("--rmbg-weights", type=str,
                   default="pretrained_weights/RMBG-1.4")
    p.add_argument("--no-download", action="store_true",
                   help="Skip automatic weight download (use cached weights).")

    # misc
    p.add_argument("--config", type=str, default=None,
                   help="Optional YAML config file. CLI args override config values.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--fp32", action="store_true",
                   help="Use float32 instead of float16 (slower, more VRAM).")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG logging.")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── merge config file + CLI args ─────────────────────────────────────────
    cfg = load_config(args.config)
    seed               = cfg.get("seed", args.seed)
    num_steps          = cfg.get("num_inference_steps", args.num_inference_steps)
    guidance           = cfg.get("guidance_scale", args.guidance_scale)
    faces              = cfg.get("faces", args.faces)
    triposg_weights    = cfg.get("triposg_weights", args.triposg_weights)
    rmbg_weights       = cfg.get("rmbg_weights", args.rmbg_weights)

    dtype = torch.float32 if args.fp32 else torch.float16

    # ── resolve output path ──────────────────────────────────────────────────
    output_path = args.output_path
    if args.output_format:
        ext = args.output_format if args.output_format.startswith(".") else f".{args.output_format}"
        output_path = str(Path(output_path).with_suffix(ext))
    validate_output_path(output_path)

    # ── load models ──────────────────────────────────────────────────────────
    pipe, rmbg_net = load_models(
        triposg_weights_dir=triposg_weights,
        rmbg_weights_dir=rmbg_weights,
        device=args.device,
        dtype=dtype,
        download=not args.no_download,
    )

    # ── run inference ────────────────────────────────────────────────────────
    if not os.path.isfile(args.image_input):
        log.error(f"Image not found: {args.image_input}")
        sys.exit(1)

    mesh = run_triposg(
        pipe=pipe,
        image_input=args.image_input,
        rmbg_net=rmbg_net,
        seed=seed,
        num_inference_steps=num_steps,
        guidance_scale=guidance,
        faces=faces,
    )

    # ── export ───────────────────────────────────────────────────────────────
    log.info(f"Exporting mesh to {output_path} …")
    mesh.export(output_path)
    log.info(f"✓ Saved to {output_path}")
