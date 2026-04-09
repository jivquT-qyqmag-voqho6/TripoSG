# -*- coding: utf-8 -*-
"""
export_utils.py
Convert TripoSG output meshes between common 3D formats.

Supported formats: GLB, GLTF, OBJ (+MTL), STL, PLY, OFF, 3MF

Usage (CLI):
    python -m scripts.export_utils --input output.glb --format obj --output-path mesh.obj

Usage (Python):
    from export_utils import export_mesh, batch_convert
    export_mesh("output.glb", "mesh.obj", fmt="obj")
    batch_convert("./glb_folder/", "./obj_folder/", src_fmt="glb", dst_fmt="obj")
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

log = logging.getLogger("triposg.export")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────
# Format registry
# ─────────────────────────────────────────────────────────────────────────────

#: extension → human name
FORMAT_NAMES: Dict[str, str] = {
    ".glb":  "Binary glTF",
    ".gltf": "ASCII glTF",
    ".obj":  "Wavefront OBJ",
    ".stl":  "STL (3D printing)",
    ".ply":  "Stanford PLY",
    ".off":  "Geomview OFF",
    ".3mf":  "3D Manufacturing Format",
}

SUPPORTED_EXTS = set(FORMAT_NAMES.keys())


def _resolve_ext(fmt: str) -> str:
    """Normalise a format string to a lowercase extension including the dot."""
    if not fmt.startswith("."):
        fmt = f".{fmt}"
    return fmt.lower()


# ─────────────────────────────────────────────────────────────────────────────
# Core export
# ─────────────────────────────────────────────────────────────────────────────

def load_mesh(path: str) -> trimesh.Trimesh:
    """
    Load a mesh from *path*.  If the loaded object is a Scene, the largest
    mesh by face count is returned.
    """
    loaded = trimesh.load(path, force="mesh", process=False)

    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values()
                  if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No meshes found in scene: {path}")
        loaded = max(meshes, key=lambda m: len(m.faces))

    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Could not load a Trimesh from {path}")

    return loaded


def export_mesh(
    input_path: str,
    output_path: str,
    fmt: Optional[str] = None,
    center: bool = False,
    normalize: bool = False,
    flip_faces: bool = False,
    merge_vertices: bool = False,
) -> trimesh.Trimesh:
    """
    Load *input_path*, optionally transform, and export to *output_path*.

    Args:
        input_path:      Source mesh file.
        output_path:     Destination file path.
        fmt:             Output format override (e.g. 'obj'). Defaults to
                         the extension of *output_path*.
        center:          Translate mesh so its centroid is at the origin.
        normalize:       Scale mesh to fit inside a unit cube.
        flip_faces:      Reverse winding order of all faces.
        merge_vertices:  Merge duplicate vertices before export.

    Returns:
        The exported trimesh.Trimesh object.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input not found: {input_path}")

    out = Path(output_path)
    ext = _resolve_ext(fmt) if fmt else out.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTS))}"
        )
    out = out.with_suffix(ext)
    out.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading {input_path} …")
    mesh = load_mesh(input_path)
    log.info(f"  Vertices: {len(mesh.vertices):,}  Faces: {len(mesh.faces):,}")

    # ── optional transforms ────────────────────────────────────────────────
    if merge_vertices:
        before = len(mesh.vertices)
        mesh.merge_vertices()
        log.info(f"  Merged vertices: {before:,} → {len(mesh.vertices):,}")

    if center:
        mesh.vertices -= mesh.centroid
        log.info("  Centred mesh at origin.")

    if normalize:
        extents = mesh.bounding_box.extents
        scale = 1.0 / extents.max()
        mesh.vertices *= scale
        log.info(f"  Normalised mesh (scale factor {scale:.4f}).")

    if flip_faces:
        mesh.faces = mesh.faces[:, ::-1]
        log.info("  Flipped face winding order.")

    # ── export ────────────────────────────────────────────────────────────
    log.info(f"Exporting to {out} ({FORMAT_NAMES.get(ext, ext)}) …")
    mesh.export(str(out))
    size_kb = out.stat().st_size / 1024
    log.info(f"  ✓ Saved  ({size_kb:.1f} KB)")

    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# Batch conversion
# ─────────────────────────────────────────────────────────────────────────────

def batch_convert(
    src_dir: str,
    dst_dir: str,
    src_fmt: str = "glb",
    dst_fmt: str = "obj",
    skip_existing: bool = True,
    **export_kwargs,
) -> List[Tuple[str, str]]:
    """
    Convert all meshes of format *src_fmt* in *src_dir* to *dst_fmt* in *dst_dir*.

    Returns a list of (input_path, output_path) tuples for successful conversions.
    """
    src_ext = _resolve_ext(src_fmt)
    dst_ext = _resolve_ext(dst_fmt)

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(src.glob(f"*{src_ext}"))
    if not files:
        log.warning(f"No {src_ext} files found in {src_dir}")
        return []

    log.info(f"Converting {len(files)} file(s): {src_ext} → {dst_ext}")
    results = []

    for f in files:
        out_path = dst / (f.stem + dst_ext)
        if skip_existing and out_path.exists():
            log.info(f"  Skipping (exists): {f.name}")
            continue
        try:
            export_mesh(str(f), str(out_path), fmt=dst_fmt, **export_kwargs)
            results.append((str(f), str(out_path)))
        except Exception as e:
            log.error(f"  Failed {f.name}: {e}")

    log.info(f"Done. {len(results)} conversion(s) completed.")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Mesh inspection
# ─────────────────────────────────────────────────────────────────────────────

def inspect_mesh(path: str) -> dict:
    """
    Return a dict of basic mesh properties for *path*.

    Keys: vertices, faces, watertight, volume, surface_area, bounds, centroid
    """
    mesh = load_mesh(path)
    info = {
        "path": path,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": mesh.is_watertight,
        "volume": float(mesh.volume) if mesh.is_watertight else None,
        "surface_area": float(mesh.area),
        "bounds": mesh.bounds.tolist(),
        "centroid": mesh.centroid.tolist(),
        "extents": mesh.bounding_box.extents.tolist(),
    }
    return info


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="TripoSG mesh export and conversion utility",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    sub = p.add_subparsers(dest="command", required=True)

    # ── convert ─────────────────────────────────────────────────────────────
    conv = sub.add_parser("convert", help="Convert a single mesh file.")
    conv.add_argument("--input",        type=str, required=True)
    conv.add_argument("--output-path",  type=str, required=True)
    conv.add_argument("--format",       type=str, default=None,
                      help="Output format override (glb, obj, stl, ply, off, 3mf).")
    conv.add_argument("--center",       action="store_true")
    conv.add_argument("--normalize",    action="store_true")
    conv.add_argument("--flip-faces",   action="store_true")
    conv.add_argument("--merge-verts",  action="store_true")

    # ── batch ────────────────────────────────────────────────────────────────
    batch = sub.add_parser("batch", help="Batch-convert a directory.")
    batch.add_argument("--src-dir",   type=str, required=True)
    batch.add_argument("--dst-dir",   type=str, required=True)
    batch.add_argument("--src-fmt",   type=str, default="glb")
    batch.add_argument("--dst-fmt",   type=str, default="obj")
    batch.add_argument("--no-skip",   action="store_true")

    # ── inspect ──────────────────────────────────────────────────────────────
    insp = sub.add_parser("inspect", help="Print mesh statistics.")
    insp.add_argument("input", type=str)

    args = p.parse_args()

    if args.command == "convert":
        export_mesh(
            input_path=args.input,
            output_path=args.output_path,
            fmt=args.format,
            center=args.center,
            normalize=args.normalize,
            flip_faces=args.flip_faces,
            merge_vertices=args.merge_verts,
        )

    elif args.command == "batch":
        batch_convert(
            src_dir=args.src_dir,
            dst_dir=args.dst_dir,
            src_fmt=args.src_fmt,
            dst_fmt=args.dst_fmt,
            skip_existing=not args.no_skip,
        )

    elif args.command == "inspect":
        import json
        info = inspect_mesh(args.input)
        print(json.dumps(info, indent=2))
