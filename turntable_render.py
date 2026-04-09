# -*- coding: utf-8 -*-
"""
turntable_render.py
Render a 360° turntable animation of a 3D mesh as a GIF or MP4.

Usage (CLI):
    python -m scripts.turntable_render \
        --mesh output.glb \
        --output turntable.gif \
        --frames 36 \
        --size 512

Usage (Python):
    from turntable_render import render_turntable
    render_turntable("output.glb", "spin.gif", frames=36)
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image

log = logging.getLogger("triposg.turntable")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Rendering helpers (software rasterisation via trimesh scene)
# ─────────────────────────────────────────────────────────────────────────────

def _load_mesh(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values()
                  if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No meshes found in {path}")
        loaded = max(meshes, key=lambda m: len(m.faces))
    return loaded


def _rotation_matrix_y(angle_deg: float) -> np.ndarray:
    """4×4 homogeneous rotation matrix around the Y axis."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([
        [ c, 0, s, 0],
        [ 0, 1, 0, 0],
        [-s, 0, c, 0],
        [ 0, 0, 0, 1],
    ], dtype=np.float64)


def _camera_transform(distance: float, elevation_deg: float = 20.0) -> np.ndarray:
    """Position the camera at *distance* along +Z, tilted down by *elevation_deg*."""
    elev = math.radians(elevation_deg)
    eye = np.array([0.0, math.sin(elev) * distance, math.cos(elev) * distance])
    target = np.zeros(3)
    up = np.array([0.0, 1.0, 0.0])

    z = eye - target;      z /= np.linalg.norm(z)
    x = np.cross(up, z);   x /= np.linalg.norm(x)
    y = np.cross(z, x)

    mat = np.eye(4)
    mat[:3, 0] = x
    mat[:3, 1] = y
    mat[:3, 2] = z
    mat[:3, 3] = eye
    return mat


def render_frame(
    mesh: trimesh.Trimesh,
    angle_deg: float,
    size: int = 512,
    bg_color: Tuple[int, int, int] = (240, 240, 240),
    light_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Image.Image:
    """
    Render a single frame of the mesh rotated by *angle_deg* around the Y axis.

    Uses trimesh's built-in offscreen renderer (pyopengl / osmesa).
    Falls back to a blank frame with metadata if rendering is unavailable.
    """
    try:
        import pyrender
        import os
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

        # ── normalise mesh to unit sphere ──────────────────────────────────
        centred = mesh.copy()
        centred.vertices -= centred.centroid
        scale = 1.0 / max(centred.bounding_sphere.primitive.radius, 1e-6)
        centred.vertices *= scale

        # ── rotate around Y ────────────────────────────────────────────────
        centred.apply_transform(_rotation_matrix_y(angle_deg))

        # ── pyrender scene ─────────────────────────────────────────────────
        scene = pyrender.Scene(bg_color=[*[c/255 for c in bg_color], 1.0])

        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.7, 0.7, 0.8, 1.0],
            metallicFactor=0.1,
            roughnessFactor=0.6,
        )
        pr_mesh = pyrender.Mesh.from_trimesh(centred, material=material)
        scene.add(pr_mesh)

        # ── lights ────────────────────────────────────────────────────────
        light = pyrender.DirectionalLight(color=list(light_color), intensity=3.0)
        scene.add(light, pose=_camera_transform(3.0, 30.0))
        fill = pyrender.DirectionalLight(color=[0.4, 0.4, 0.5], intensity=1.0)
        scene.add(fill, pose=_camera_transform(3.0, -30.0))

        # ── camera ───────────────────────────────────────────────────────
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0, aspectRatio=1.0)
        scene.add(camera, pose=_camera_transform(2.5, 20.0))

        # ── render ───────────────────────────────────────────────────────
        renderer = pyrender.OffscreenRenderer(size, size)
        colour, _ = renderer.render(scene)
        renderer.delete()
        return Image.fromarray(colour)

    except ImportError:
        # ── fallback: flat-shaded numpy render using trimesh ───────────────
        log.warning("pyrender not found. Using trimesh fallback renderer.")
        scene = trimesh.scene.scene.Scene(geometry={"mesh": mesh.copy()})
        scene.geometry["mesh"].apply_transform(_rotation_matrix_y(angle_deg))

        png_bytes = scene.save_image(resolution=(size, size), visible=True)
        if png_bytes:
            import io
            return Image.open(io.BytesIO(png_bytes)).convert("RGB")

        # last resort: grey placeholder
        img = Image.new("RGB", (size, size), color=bg_color)
        return img


# ─────────────────────────────────────────────────────────────────────────────
# Main render function
# ─────────────────────────────────────────────────────────────────────────────

def render_turntable(
    mesh_path: str,
    output_path: str = "turntable.gif",
    frames: int = 36,
    size: int = 512,
    fmt: str = "gif",
    fps: int = 12,
    bg_color: Tuple[int, int, int] = (240, 240, 240),
    elevation: float = 20.0,
) -> List[Image.Image]:
    """
    Render a 360° turntable of *mesh_path* and save to *output_path*.

    Args:
        mesh_path:   Source mesh file.
        output_path: Output file (.gif or .mp4).
        frames:      Number of rotation steps (36 = 10° per frame).
        size:        Render resolution (square).
        fmt:         'gif' or 'mp4'.
        fps:         Playback frame rate.
        bg_color:    Background RGB colour.
        elevation:   Camera elevation angle in degrees.

    Returns:
        List of PIL Image frames.
    """
    log.info(f"Loading mesh: {mesh_path}")
    mesh = _load_mesh(mesh_path)
    log.info(f"  Vertices={len(mesh.vertices):,}  Faces={len(mesh.faces):,}")

    angles = [360.0 * i / frames for i in range(frames)]
    pil_frames: List[Image.Image] = []

    log.info(f"Rendering {frames} frames at {size}×{size} …")
    for i, angle in enumerate(angles):
        frame = render_frame(mesh, angle, size=size, bg_color=bg_color)
        pil_frames.append(frame)
        if (i + 1) % 9 == 0 or i == len(angles) - 1:
            log.info(f"  {i + 1}/{frames} frames done")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    if fmt.lower() == "gif":
        duration_ms = int(1000 / fps)
        pil_frames[0].save(
            output_path,
            format="GIF",
            append_images=pil_frames[1:],
            save_all=True,
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        size_kb = Path(output_path).stat().st_size / 1024
        log.info(f"✓ GIF saved to {output_path}  ({size_kb:.0f} KB)")

    elif fmt.lower() == "mp4":
        try:
            import imageio
            writer = imageio.get_writer(output_path, fps=fps, codec="libx264",
                                        quality=8, macro_block_size=1)
            for frame in pil_frames:
                writer.append_data(np.array(frame))
            writer.close()
            log.info(f"✓ MP4 saved to {output_path}")
        except ImportError:
            log.error("imageio and imageio-ffmpeg are required for MP4 output. "
                      "Install with: pip install imageio imageio-ffmpeg")
            raise

    return pil_frames


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="TripoSG turntable renderer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mesh",    type=str, required=True, help="Input mesh file.")
    p.add_argument("--output",  type=str, default="turntable.gif")
    p.add_argument("--frames",  type=int, default=36)
    p.add_argument("--size",    type=int, default=512)
    p.add_argument("--fps",     type=int, default=12)
    p.add_argument("--format",  type=str, default="gif", choices=["gif", "mp4"])
    p.add_argument("--elevation", type=float, default=20.0)
    args = p.parse_args()

    render_turntable(
        mesh_path=args.mesh,
        output_path=args.output,
        frames=args.frames,
        size=args.size,
        fmt=args.format,
        fps=args.fps,
        elevation=args.elevation,
    )
