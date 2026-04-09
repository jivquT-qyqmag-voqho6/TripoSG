# -*- coding: utf-8 -*-
"""
texture_utils.py
Utilities for projecting image colour onto a TripoSG mesh (texture baking).

This module provides simple front-face UV-projection texturing. For production
use cases, consider a full PBR texturing pipeline (e.g. TEXTure or Paint3D).

Usage (CLI):
    python -m scripts.texture_utils \
        --mesh output.glb \
        --image source_image.png \
        --output textured.glb \
        --texture-size 1024

Usage (Python):
    from texture_utils import bake_projection_texture
    mesh = bake_projection_texture("output.glb", "image.png", texture_size=1024)
    mesh.export("textured.glb")
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import trimesh
from PIL import Image

log = logging.getLogger("triposg.texture")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# UV helpers
# ─────────────────────────────────────────────────────────────────────────────

def spherical_uv_projection(vertices: np.ndarray) -> np.ndarray:
    """
    Map mesh vertices to UV coordinates using spherical projection.

    Args:
        vertices: (N, 3) float32 array of vertex positions.

    Returns:
        (N, 2) float32 UV array in [0, 1].
    """
    # normalise to unit sphere
    norms = np.linalg.norm(vertices, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    v = vertices / norms

    u = 0.5 + np.arctan2(v[:, 2], v[:, 0]) / (2.0 * np.pi)
    vv = 0.5 - np.arcsin(np.clip(v[:, 1], -1.0, 1.0)) / np.pi
    return np.stack([u, vv], axis=1).astype(np.float32)


def planar_uv_projection(
    vertices: np.ndarray,
    axis: str = "z",
) -> np.ndarray:
    """
    Orthographic (planar) UV projection along *axis*.

    Args:
        vertices: (N, 3) float32 array.
        axis:     Projection axis: 'x', 'y', or 'z' (front face = +z by default).

    Returns:
        (N, 2) float32 UV array in [0, 1].
    """
    axis_map = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}
    i, j = axis_map[axis.lower()]
    coords = vertices[:, [i, j]]
    mn, mx = coords.min(0), coords.max(0)
    span = mx - mn
    span = np.where(span < 1e-8, 1.0, span)
    uv = (coords - mn) / span
    return uv.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Texture baking
# ─────────────────────────────────────────────────────────────────────────────

def load_mesh(path: str) -> trimesh.Trimesh:
    """Load a mesh, returning the largest Trimesh in a Scene if necessary."""
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values()
                  if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No meshes in scene: {path}")
        loaded = max(meshes, key=lambda m: len(m.faces))
    return loaded


def bake_projection_texture(
    mesh_path: str,
    image_path: str,
    texture_size: int = 1024,
    projection: str = "spherical",
    projection_axis: str = "z",
    output_path: Optional[str] = None,
) -> trimesh.Trimesh:
    """
    Bake a texture onto *mesh_path* by projecting *image_path* onto it.

    Args:
        mesh_path:       Path to input mesh (any trimesh-supported format).
        image_path:      Path to the source texture/photo.
        texture_size:    Output texture resolution (square).
        projection:      'spherical' or 'planar'.
        projection_axis: For planar projection: 'x', 'y', or 'z'.
        output_path:     If set, exports the textured mesh here.

    Returns:
        trimesh.Trimesh with vertex colours derived from the projected image.
    """
    log.info(f"Loading mesh: {mesh_path}")
    mesh = load_mesh(mesh_path)
    log.info(f"  Vertices: {len(mesh.vertices):,}  Faces: {len(mesh.faces):,}")

    log.info(f"Loading texture image: {image_path}")
    img = Image.open(image_path).convert("RGB").resize((texture_size, texture_size))
    img_arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)
    H, W = img_arr.shape[:2]

    # ── compute UV coordinates ─────────────────────────────────────────────
    log.info(f"Computing UV coordinates  projection={projection}")
    if projection == "spherical":
        uv = spherical_uv_projection(mesh.vertices)
    elif projection == "planar":
        uv = planar_uv_projection(mesh.vertices, axis=projection_axis)
    else:
        raise ValueError(f"Unknown projection: {projection!r}. Use 'spherical' or 'planar'.")

    # ── sample image colours at UV positions ──────────────────────────────
    px = (uv[:, 0] * (W - 1)).clip(0, W - 1).astype(np.int32)
    py = ((1.0 - uv[:, 1]) * (H - 1)).clip(0, H - 1).astype(np.int32)
    vertex_colours = img_arr[py, px]  # (N, 3) in [0, 1]

    # ── assign as vertex colours ──────────────────────────────────────────
    alpha = np.ones((len(mesh.vertices), 1), dtype=np.float32)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.concatenate([vertex_colours, alpha], axis=1),
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(output_path)
        log.info(f"✓ Saved textured mesh to {output_path}")

    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# Colour analysis
# ─────────────────────────────────────────────────────────────────────────────

def dominant_colours(
    image_path: str,
    n: int = 5,
    resize: int = 64,
) -> np.ndarray:
    """
    Extract the *n* dominant colours from an image using k-means clustering.

    Args:
        image_path: Path to the source image.
        n:          Number of colour clusters.
        resize:     Resize image to this size before clustering (for speed).

    Returns:
        (n, 3) uint8 array of dominant RGB colours.
    """
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        raise ImportError("scikit-learn is required for dominant_colours. "
                          "Install with: pip install scikit-learn")

    img = Image.open(image_path).convert("RGB").resize((resize, resize))
    pixels = np.array(img).reshape(-1, 3).astype(np.float32)
    km = KMeans(n_clusters=n, n_init=5, random_state=0).fit(pixels)
    centres = km.cluster_centers_.astype(np.uint8)
    return centres


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="TripoSG texture baking utility",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mesh",        type=str, required=True,
                   help="Input mesh file (GLB, OBJ, etc.).")
    p.add_argument("--image",       type=str, required=True,
                   help="Source image to project as texture.")
    p.add_argument("--output",      type=str, default="textured.glb",
                   help="Output file path.")
    p.add_argument("--texture-size", type=int, default=1024,
                   help="Texture resolution (square).")
    p.add_argument("--projection",  type=str, default="spherical",
                   choices=["spherical", "planar"],
                   help="UV projection mode.")
    p.add_argument("--axis",        type=str, default="z",
                   choices=["x", "y", "z"],
                   help="Projection axis (planar only).")

    args = p.parse_args()

    bake_projection_texture(
        mesh_path=args.mesh,
        image_path=args.image,
        texture_size=args.texture_size,
        projection=args.projection,
        projection_axis=args.axis,
        output_path=args.output,
    )
