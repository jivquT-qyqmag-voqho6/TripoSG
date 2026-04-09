# -*- coding: utf-8 -*-
"""
inference_vae.py
Full VAE encode → decode pipeline for TripoSG.

Encodes surface point cloud data into latent space, then decodes back to a mesh.
Useful for testing the VAE in isolation or for latent-space manipulation.

Requires torch-cluster and uncommenting Line 15 in:
    triposg/models/autoencoders/autoencoder_kl_triposg.py

Usage:
    python -m scripts.inference_vae \
        --surface-input assets/example_data_point/surface_point_demo.npy \
        --output-path vae_output.glb
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from triposg.inference_utils import hierarchical_extract_geometry
from triposg.models.autoencoders import TripoSGVAEModel

log = logging.getLogger("triposg.vae")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_surface(
    data_path: str,
    num_pc: int = 204800,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Load a surface point cloud from a .npy file.

    The .npy file must contain a dict with:
        - "surface_points":  (N, 3) float array of XYZ positions
        - "surface_normals": (N, 3) float array of surface normals

    Args:
        data_path: Path to the .npy file.
        num_pc:    Number of points to randomly sample (default 204800).
        device:    Target device.
        dtype:     Target dtype.

    Returns:
        (1, num_pc, 6) tensor of [xyz | normal] concatenated columns.
    """
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Surface data not found: {data_path}")

    log.info(f"Loading surface data from {data_path} …")
    data = np.load(data_path, allow_pickle=True).tolist()

    surface = data["surface_points"]   # (N, 3)
    normal  = data["surface_normals"]  # (N, 3)

    if surface.shape[0] < num_pc:
        log.warning(
            f"Requested {num_pc} points but only {surface.shape[0]} available. "
            "Sampling with replacement."
        )
        replace = True
    else:
        replace = False

    rng = np.random.default_rng()
    ind = rng.choice(surface.shape[0], num_pc, replace=replace)

    surface_t = torch.FloatTensor(surface[ind])
    normal_t  = torch.FloatTensor(normal[ind])
    combined  = torch.cat([surface_t, normal_t], dim=-1).unsqueeze(0)

    log.info(f"Surface tensor: {combined.shape}  dtype={dtype}")
    return combined.to(device, dtype=dtype)


# ─────────────────────────────────────────────────────────────────────────────
# VAE encode / decode
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_vae(
    vae: TripoSGVAEModel,
    surface: torch.Tensor,
    device: str = "cuda",
    bounds: tuple = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
    dense_octree_depth: int = 8,
    hierarchical_octree_depth: int = 9,
    deterministic: bool = False,
) -> trimesh.Trimesh:
    """
    Encode surface points to latents, then decode back to a mesh.

    Args:
        vae:                     Loaded TripoSGVAEModel.
        surface:                 (1, N, 6) surface tensor.
        device:                  Compute device.
        bounds:                  Bounding box for geometry extraction.
        dense_octree_depth:      Coarse octree resolution.
        hierarchical_octree_depth: Fine octree resolution.
        deterministic:           If True, use the latent mean instead of sampling.

    Returns:
        trimesh.Trimesh
    """
    t0 = time.perf_counter()

    # ── encode ────────────────────────────────────────────────────────────
    log.info("Encoding surface to latent space …")
    posterior = vae.encode(surface).latent_dist
    if deterministic:
        sample = posterior.mean
        log.info("  Using deterministic latent mean (no stochastic sampling).")
    else:
        sample = posterior.sample()
        log.info(f"  Sampled latent  shape={sample.shape}")

    # ── decode ────────────────────────────────────────────────────────────
    log.info(
        f"Decoding latents to mesh  "
        f"dense_depth={dense_octree_depth}  hier_depth={hierarchical_octree_depth} …"
    )
    geometric_func = lambda x: vae.decode(sample, sampled_points=x).sample
    output = hierarchical_extract_geometry(
        geometric_func,
        device,
        bounds=bounds,
        dense_octree_depth=dense_octree_depth,
        hierarchical_octree_depth=hierarchical_octree_depth,
    )

    mesh_v_f = output[0]
    if mesh_v_f[0] is None:
        raise RuntimeError("Geometry extraction produced no mesh. "
                           "Try adjusting bounds or octree depths.")

    mesh = trimesh.Trimesh(
        vertices=mesh_v_f[0].astype(np.float32),
        faces=mesh_v_f[1],
    )
    elapsed = time.perf_counter() - t0
    log.info(
        f"VAE complete in {elapsed:.1f}s  "
        f"vertices={len(mesh.vertices):,}  faces={len(mesh.faces):,}  "
        f"watertight={mesh.is_watertight}"
    )
    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TripoSG VAE encode/decode pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--surface-input", type=str, required=True,
                        help="Path to a .npy file with surface_points and surface_normals.")
    parser.add_argument("--output-path",   type=str, default="vae_output.glb",
                        help="Output mesh path.")
    parser.add_argument("--num-pc",        type=int, default=204800,
                        help="Number of surface points to sample.")
    parser.add_argument("--dense-octree-depth",        type=int, default=8)
    parser.add_argument("--hierarchical-octree-depth", type=int, default=9)
    parser.add_argument("--deterministic", action="store_true",
                        help="Use the latent mean instead of stochastic sampling.")
    parser.add_argument("--weights-dir",   type=str,
                        default="pretrained_weights/TripoSG")
    parser.add_argument("--no-download",   action="store_true")
    parser.add_argument("--device",        type=str, default="cuda")
    parser.add_argument("--fp32",          action="store_true")
    parser.add_argument("--verbose",       action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    device = args.device
    dtype  = torch.float32 if args.fp32 else torch.float16

    # ── download weights ─────────────────────────────────────────────────
    if not args.no_download:
        log.info("Checking / downloading TripoSG weights …")
        snapshot_download(repo_id="VAST-AI/TripoSG", local_dir=args.weights_dir)

    # ── load VAE ─────────────────────────────────────────────────────────
    log.info("Loading VAE …")
    vae: TripoSGVAEModel = TripoSGVAEModel.from_pretrained(
        args.weights_dir,
        subfolder="vae",
    ).to(device, dtype=dtype)

    # ── run pipeline ──────────────────────────────────────────────────────
    surface = load_surface(args.surface_input, num_pc=args.num_pc,
                           device=device, dtype=dtype)

    with torch.no_grad():
        mesh = run_vae(
            vae=vae,
            surface=surface,
            device=device,
            dense_octree_depth=args.dense_octree_depth,
            hierarchical_octree_depth=args.hierarchical_octree_depth,
            deterministic=args.deterministic,
        )

    # ── export ────────────────────────────────────────────────────────────
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out))
    log.info(f"✓ Saved to {out}")
