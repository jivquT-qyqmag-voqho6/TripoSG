# -*- coding: utf-8 -*-
"""
mesh_repair.py
Automated mesh repair: fill holes, fix winding, remove degenerates, deduplicate vertices.

Usage (CLI):
    python -m scripts.mesh_repair --mesh broken.glb --output repaired.glb

Usage (Python):
    from mesh_repair import repair_mesh
    mesh = repair_mesh("broken.glb", "fixed.glb", fill_holes=True)
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

log = logging.getLogger("triposg.repair")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Core repair
# ─────────────────────────────────────────────────────────────────────────────

def repair_mesh(
    mesh_path: str,
    output_path: Optional[str] = None,
    fill_holes: bool = True,
    fix_winding: bool = True,
    remove_degenerate: bool = True,
    merge_vertices: bool = True,
    merge_threshold: float = 1e-6,
    remove_unreferenced: bool = True,
    verbose: bool = False,
) -> trimesh.Trimesh:
    """
    Load a mesh and apply a sequence of repair operations.

    Args:
        mesh_path:           Path to input mesh.
        output_path:         If set, saves repaired mesh here.
        fill_holes:          Fill boundary (open) edges.
        fix_winding:         Make face winding order consistent.
        remove_degenerate:   Remove zero-area faces.
        merge_vertices:      Weld duplicate vertices within *merge_threshold*.
        merge_threshold:     Distance below which vertices are merged.
        remove_unreferenced: Remove vertices not used by any face.
        verbose:             Log detailed per-step statistics.

    Returns:
        Repaired trimesh.Trimesh.
    """
    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    log.info(f"Loading mesh: {mesh_path}")
    loaded = trimesh.load(mesh_path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values()
                  if isinstance(g, trimesh.Trimesh)]
        loaded = max(meshes, key=lambda m: len(m.faces)) if meshes else None
    if loaded is None or not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Could not load a mesh from {mesh_path}")

    mesh: trimesh.Trimesh = loaded
    _log_stats("Input", mesh, verbose)

    # ── 1. remove degenerate faces ────────────────────────────────────────
    if remove_degenerate:
        before = len(mesh.faces)
        mask = mesh.triangles_cross.any(axis=1)  # non-zero cross product = non-degenerate
        if not mask.all():
            mesh.update_faces(mask)
            if verbose:
                log.info(f"  Removed {before - len(mesh.faces)} degenerate faces.")

    # ── 2. remove unreferenced vertices ──────────────────────────────────
    if remove_unreferenced:
        before = len(mesh.vertices)
        mesh.remove_unreferenced_vertices()
        if verbose:
            log.info(f"  Removed {before - len(mesh.vertices)} unreferenced vertices.")

    # ── 3. merge close vertices ───────────────────────────────────────────
    if merge_vertices:
        before = len(mesh.vertices)
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        if verbose:
            log.info(f"  Merged vertices: {before} → {len(mesh.vertices)}")

    # ── 4. fix winding order ─────────────────────────────────────────────
    if fix_winding:
        trimesh.repair.fix_winding(mesh)
        if verbose:
            log.info("  Fixed face winding order.")

    # ── 5. fix surface normals ────────────────────────────────────────────
    trimesh.repair.fix_normals(mesh, multibody=True)
    if verbose:
        log.info("  Fixed surface normals.")

    # ── 6. fill holes ─────────────────────────────────────────────────────
    if fill_holes:
        open_before = _count_open_edges(mesh)
        if open_before > 0:
            trimesh.repair.fill_holes(mesh)
            open_after = _count_open_edges(mesh)
            log.info(f"  Hole filling: {open_before} → {open_after} open edges.")
        else:
            if verbose:
                log.info("  No open edges found; skipping hole fill.")

    _log_stats("Output", mesh, always=True)

    # ── export ────────────────────────────────────────────────────────────
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(output_path)
        log.info(f"✓ Repaired mesh saved to {output_path}")

    return mesh


def _count_open_edges(mesh: trimesh.Trimesh) -> int:
    """Count edges referenced by only one face (boundary edges)."""
    try:
        return len(mesh.faces_unique_edges) - len(mesh.face_adjacency)
    except Exception:
        return 0


def _log_stats(label: str, mesh: trimesh.Trimesh, verbose: bool = False, always: bool = False):
    if verbose or always:
        log.info(
            f"  [{label}]  "
            f"vertices={len(mesh.vertices):,}  "
            f"faces={len(mesh.faces):,}  "
            f"watertight={mesh.is_watertight}  "
            f"volume={mesh.volume:.4f}" if mesh.is_watertight else
            f"  [{label}]  vertices={len(mesh.vertices):,}  "
            f"faces={len(mesh.faces):,}  watertight={mesh.is_watertight}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Batch repair
# ─────────────────────────────────────────────────────────────────────────────

def batch_repair(
    src_dir: str,
    dst_dir: str,
    ext: str = ".glb",
    skip_existing: bool = True,
    **repair_kwargs,
) -> dict:
    """Repair all meshes in *src_dir* and save to *dst_dir*."""
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob(f"*{ext}"))
    results = {}

    for f in files:
        out = dst / f.name
        if skip_existing and out.exists():
            results[f.stem] = "skipped"
            continue
        try:
            repair_mesh(str(f), str(out), **repair_kwargs)
            results[f.stem] = "ok"
        except Exception as e:
            log.error(f"  Failed {f.name}: {e}")
            results[f.stem] = f"error: {e}"

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="TripoSG mesh repair utility",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mesh",    type=str, required=True)
    p.add_argument("--output",  type=str, default=None,
                   help="Output path. Defaults to <input>_repaired.glb")
    p.add_argument("--no-fill-holes",  dest="fill_holes",  action="store_false")
    p.add_argument("--no-fix-winding", dest="fix_winding", action="store_false")
    p.add_argument("--no-merge",       dest="merge_vertices", action="store_false")
    p.add_argument("--verbose",        action="store_true")
    args = p.parse_args()

    out = args.output or str(
        Path(args.mesh).with_stem(Path(args.mesh).stem + "_repaired")
    )

    repair_mesh(
        mesh_path=args.mesh,
        output_path=out,
        fill_holes=args.fill_holes,
        fix_winding=args.fix_winding,
        merge_vertices=args.merge_vertices,
        verbose=args.verbose,
    )
