# -*- coding: utf-8 -*-
"""
server.py
FastAPI REST server for TripoSG — exposes HTTP endpoints for all generation
and utility functions so any language / tool can call them over the network.

Usage:
    pip install fastapi uvicorn python-multipart
    python server.py [--host 0.0.0.0] [--port 8000] [--workers 1]

Endpoints:
    POST /generate/image      — image → 3D mesh
    POST /generate/scribble   — scribble + prompt → 3D mesh
    POST /convert             — format conversion
    POST /repair              — mesh repair
    POST /texture             — texture baking
    POST /remove-background   — background removal
    GET  /health              — liveness probe
    GET  /docs                — Swagger UI (automatic)
"""

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

# ── FastAPI ──────────────────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse
    import uvicorn
except ImportError:
    print("Install FastAPI: pip install fastapi uvicorn python-multipart", file=sys.stderr)
    sys.exit(1)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

log = logging.getLogger("triposg.server")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="TripoSG API",
    description="REST API for TripoSG — high-fidelity image-to-3D generation.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── lazy model cache ──────────────────────────────────────────────────────────
_pipe = _rmbg = _pipe_scrib = None

def _models():
    global _pipe, _rmbg
    if _pipe is None:
        import torch
        from inference_triposg import load_models
        _pipe, _rmbg = load_models(device="cuda", dtype=torch.float16)
    return _pipe, _rmbg

def _scribble_pipe():
    global _pipe_scrib
    if _pipe_scrib is None:
        import torch
        from huggingface_hub import snapshot_download
        from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline
        d = "pretrained_weights/TripoSG-scribble"
        snapshot_download("VAST-AI/TripoSG-scribble", local_dir=d)
        _pipe_scrib = TripoSGScribblePipeline.from_pretrained(d).to("cuda", torch.float16)
    return _pipe_scrib

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

async def _save_upload(upload: UploadFile, suffix: str) -> str:
    """Save an uploaded file to a temp path and return it."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        content = await upload.read()
        f.write(content)
        return f.name


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "triposg"}


@app.post("/generate/image", summary="Image → 3D mesh")
async def generate_from_image(
    image: UploadFile = File(..., description="Input image (PNG/JPG/WEBP)"),
    seed: int = Form(42),
    num_inference_steps: int = Form(50),
    guidance_scale: float = Form(7.0),
    faces: int = Form(-1, description="Max faces; -1 = unlimited"),
    output_format: str = Form("glb"),
):
    """Generate a 3D mesh from a single image."""
    import torch
    from inference_triposg import run_triposg

    suffix = Path(image.filename).suffix or ".png"
    img_tmp = await _save_upload(image, suffix)

    try:
        pipe, rmbg = _models()
        with torch.no_grad():
            mesh = run_triposg(
                pipe=pipe, image_input=img_tmp, rmbg_net=rmbg,
                seed=seed, num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale, faces=faces,
            )
        ext = output_format if output_format.startswith(".") else f".{output_format}"
        out_tmp = tempfile.mktemp(suffix=ext)
        mesh.export(out_tmp)
        return FileResponse(
            out_tmp,
            media_type="model/gltf-binary",
            filename=f"mesh{ext}",
            headers={
                "X-Vertices": str(len(mesh.vertices)),
                "X-Faces":    str(len(mesh.faces)),
                "X-Watertight": str(mesh.is_watertight),
            },
        )
    except Exception as e:
        log.exception("generate_from_image failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(img_tmp)


@app.post("/generate/scribble", summary="Scribble + prompt → 3D mesh")
async def generate_from_scribble(
    image:               UploadFile = File(...),
    prompt:              str   = Form(...),
    seed:                int   = Form(42),
    num_inference_steps: int   = Form(16),
    scribble_confidence: float = Form(0.4),
    prompt_confidence:   float = Form(1.0),
):
    """Generate a 3D mesh from a sketch and text prompt."""
    import torch
    from inference_triposg_scribble import run_triposg_scribble

    suffix = Path(image.filename).suffix or ".png"
    img_tmp = await _save_upload(image, suffix)

    try:
        pipe = _scribble_pipe()
        with torch.no_grad():
            mesh = run_triposg_scribble(
                pipe=pipe, image_input=img_tmp, prompt=prompt,
                seed=seed, num_inference_steps=num_inference_steps,
                scribble_confidence=scribble_confidence,
                prompt_confidence=prompt_confidence,
            )
        out_tmp = tempfile.mktemp(suffix=".glb")
        mesh.export(out_tmp)
        return FileResponse(out_tmp, media_type="model/gltf-binary",
                            filename="mesh.glb")
    except Exception as e:
        log.exception("generate_from_scribble failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(img_tmp)


@app.post("/convert", summary="Convert mesh format")
async def convert_mesh(
    mesh:          UploadFile = File(...),
    output_format: str        = Form("obj"),
    center:        bool       = Form(False),
    normalize:     bool       = Form(False),
):
    """Convert a mesh file to a different format."""
    from export_utils import export_mesh

    suffix = Path(mesh.filename).suffix or ".glb"
    in_tmp  = await _save_upload(mesh, suffix)
    ext     = output_format if output_format.startswith(".") else f".{output_format}"
    out_tmp = tempfile.mktemp(suffix=ext)

    try:
        result = export_mesh(in_tmp, out_tmp, fmt=output_format,
                             center=center, normalize=normalize)
        return FileResponse(out_tmp, filename=f"converted{ext}",
                            headers={"X-Vertices": str(len(result.vertices)),
                                     "X-Faces":    str(len(result.faces))})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(in_tmp)


@app.post("/repair", summary="Repair a mesh")
async def repair_mesh_endpoint(
    mesh:        UploadFile = File(...),
    fill_holes:  bool = Form(True),
    fix_winding: bool = Form(True),
):
    """Repair a mesh: fill holes, fix winding, remove degenerate faces."""
    from mesh_repair import repair_mesh

    suffix  = Path(mesh.filename).suffix or ".glb"
    in_tmp  = await _save_upload(mesh, suffix)
    out_tmp = tempfile.mktemp(suffix=suffix)

    try:
        result = repair_mesh(in_tmp, out_tmp, fill_holes=fill_holes,
                             fix_winding=fix_winding)
        return FileResponse(out_tmp, filename=f"repaired{suffix}",
                            headers={"X-Watertight": str(result.is_watertight),
                                     "X-Faces":      str(len(result.faces))})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(in_tmp)


@app.post("/texture", summary="Bake texture onto mesh")
async def texture_mesh(
    mesh:         UploadFile = File(...),
    image:        UploadFile = File(...),
    texture_size: int   = Form(1024),
    projection:   str   = Form("spherical"),
    axis:         str   = Form("z"),
):
    """Project an image onto a mesh as vertex colours."""
    from texture_utils import bake_projection_texture

    mesh_tmp  = await _save_upload(mesh,  Path(mesh.filename).suffix or ".glb")
    image_tmp = await _save_upload(image, Path(image.filename).suffix or ".png")
    out_tmp   = tempfile.mktemp(suffix=".glb")

    try:
        result = bake_projection_texture(
            mesh_path=mesh_tmp, image_path=image_tmp,
            texture_size=texture_size, projection=projection,
            projection_axis=axis, output_path=out_tmp,
        )
        return FileResponse(out_tmp, media_type="model/gltf-binary",
                            filename="textured.glb")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(mesh_tmp); os.unlink(image_tmp)


@app.post("/remove-background", summary="Remove image background")
async def remove_bg(
    image:     UploadFile = File(...),
    threshold: float      = Form(0.5),
):
    """Remove the background from an image using BriaRMBG."""
    from image_process import auto_remove_background
    _, rmbg = _models()

    suffix  = Path(image.filename).suffix or ".png"
    in_tmp  = await _save_upload(image, suffix)
    out_tmp = tempfile.mktemp(suffix=".png")

    try:
        result = auto_remove_background(in_tmp, rmbg, threshold=threshold)
        result.save(out_tmp)
        return FileResponse(out_tmp, media_type="image/png", filename="nobg.png")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(in_tmp)


@app.post("/inspect", summary="Get mesh statistics")
async def inspect(mesh: UploadFile = File(...)):
    """Return JSON statistics about a mesh file."""
    from export_utils import inspect_mesh
    suffix  = Path(mesh.filename).suffix or ".glb"
    in_tmp  = await _save_upload(mesh, suffix)
    try:
        return JSONResponse(inspect_mesh(in_tmp))
    finally:
        os.unlink(in_tmp)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host",    default="0.0.0.0")
    p.add_argument("--port",    type=int, default=8000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reload",  action="store_true")
    args = p.parse_args()

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
        log_level="info",
    )
