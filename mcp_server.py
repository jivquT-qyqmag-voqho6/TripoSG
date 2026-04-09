# -*- coding: utf-8 -*-
"""
mcp_server.py
TripoSG MCP (Model Context Protocol) Server.

Exposes TripoSG capabilities as MCP tools so that any MCP-compatible host
(Claude Desktop, VS Code Copilot, Cursor, etc.) can generate 3D meshes,
convert formats, inspect meshes, and bake textures — all from natural language.

Setup:
    pip install mcp

Run:
    python mcp_server.py                        # stdio transport (default)
    python mcp_server.py --transport sse        # SSE transport on port 8765
    python mcp_server.py --transport sse --port 9000

Claude Desktop config (~/.config/claude/claude_desktop_config.json):
    {
      "mcpServers": {
        "triposg": {
          "command": "python",
          "args": ["/path/to/triposg/mcp_server.py"],
          "env": { "TRIPOSG_DEVICE": "cuda" }
        }
      }
    }
"""

import asyncio
import base64
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

# ── MCP SDK ──────────────────────────────────────────────────────────────────
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.server.sse import SseServerTransport
    from mcp.types import (
        CallToolResult,
        ImageContent,
        TextContent,
        Tool,
    )
except ImportError:
    print(
        "ERROR: The 'mcp' package is required.\n"
        "Install with: pip install mcp\n"
        "Docs: https://github.com/modelcontextprotocol/python-sdk",
        file=sys.stderr,
    )
    sys.exit(1)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

log = logging.getLogger("triposg.mcp")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Lazy model cache
# ─────────────────────────────────────────────────────────────────────────────

_DEVICE = os.environ.get("TRIPOSG_DEVICE", "cuda")
_WEIGHTS_TRIPOSG = os.environ.get("TRIPOSG_WEIGHTS", "pretrained_weights/TripoSG")
_WEIGHTS_RMBG    = os.environ.get("RMBG_WEIGHTS",    "pretrained_weights/RMBG-1.4")
_WEIGHTS_SCRIB   = os.environ.get("TRIPOSG_SCRIBBLE_WEIGHTS", "pretrained_weights/TripoSG-scribble")

_pipe        = None
_rmbg_net    = None
_pipe_scrib  = None


def _get_models():
    global _pipe, _rmbg_net
    if _pipe is None:
        import torch
        from inference_triposg import load_models
        _pipe, _rmbg_net = load_models(
            triposg_weights_dir=_WEIGHTS_TRIPOSG,
            rmbg_weights_dir=_WEIGHTS_RMBG,
            device=_DEVICE,
            dtype=torch.float16,
        )
    return _pipe, _rmbg_net


def _get_scribble_pipe():
    global _pipe_scrib
    if _pipe_scrib is None:
        import torch
        from huggingface_hub import snapshot_download
        from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline
        snapshot_download(repo_id="VAST-AI/TripoSG-scribble", local_dir=_WEIGHTS_SCRIB)
        _pipe_scrib = TripoSGScribblePipeline.from_pretrained(_WEIGHTS_SCRIB).to(_DEVICE, torch.float16)
    return _pipe_scrib


# ─────────────────────────────────────────────────────────────────────────────
# Tool helpers
# ─────────────────name__──────────────────────────────────────────────────────

def _save_temp(mesh, fmt: str = "glb") -> str:
    """Export mesh to a temporary file and return the path."""
    ext = fmt if fmt.startswith(".") else f".{fmt}"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        path = f.name
    mesh.export(path)
    return path


def _mesh_stats(mesh) -> str:
    return (
        f"vertices={len(mesh.vertices):,}  "
        f"faces={len(mesh.faces):,}  "
        f"watertight={mesh.is_watertight}  "
        f"bounds={mesh.bounds.tolist()}"
    )


def _glb_as_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ─────────────────────────────────────────────────────────────────────────────
# MCP Server definition
# ─────────────────────────────────────────────────────────────────────────────

server = Server("triposg")


# ── Tool manifest ─────────────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="generate_3d_from_image",
            description=(
                "Generate a 3D mesh from a single image using TripoSG. "
                "Accepts a local file path or a base64-encoded PNG/JPEG. "
                "Returns the output GLB file path and mesh statistics."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Absolute path to the input image file.",
                    },
                    "image_base64": {
                        "type": "string",
                        "description": "Base64-encoded image data (alternative to image_path).",
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Where to save the GLB file. Defaults to a temp file.",
                    },
                    "seed": {"type": "integer", "default": 42},
                    "num_inference_steps": {"type": "integer", "default": 50,
                                            "description": "Diffusion steps (10–100)."},
                    "guidance_scale": {"type": "number", "default": 7.0,
                                       "description": "CFG guidance (5–9 recommended)."},
                    "faces": {"type": "integer", "default": -1,
                              "description": "Max faces after simplification. -1 = unlimited."},
                    "output_format": {"type": "string", "default": "glb",
                                      "enum": ["glb", "obj", "stl", "ply"]},
                },
                "oneOf": [
                    {"required": ["image_path"]},
                    {"required": ["image_base64"]},
                ],
            },
        ),

        Tool(
            name="generate_3d_from_scribble",
            description=(
                "Generate a 3D mesh from a hand-drawn sketch + text prompt using "
                "TripoSG-scribble (fast, ~8s). Great for quick shape prototyping."
            ),
            inputSchema={
                "type": "object",
                "required": ["image_path", "prompt"],
                "properties": {
                    "image_path": {"type": "string",
                                   "description": "Path to the scribble/sketch image."},
                    "prompt": {"type": "string",
                               "description": "Text description, e.g. 'a cat with wings'."},
                    "output_path": {"type": "string"},
                    "seed": {"type": "integer", "default": 42},
                    "num_inference_steps": {"type": "integer", "default": 16},
                    "scribble_confidence": {
                        "type": "number", "default": 0.4,
                        "description": "How strongly the sketch guides shape (0.3–0.5 recommended).",
                    },
                    "prompt_confidence": {"type": "number", "default": 1.0},
                },
            },
        ),

        Tool(
            name="convert_mesh",
            description=(
                "Convert a 3D mesh file between formats: GLB, OBJ, STL, PLY, OFF. "
                "Optionally center, normalize, or simplify the mesh."
            ),
            inputSchema={
                "type": "object",
                "required": ["input_path", "output_format"],
                "properties": {
                    "input_path":    {"type": "string"},
                    "output_path":   {"type": "string",
                                     "description": "Defaults to same dir, new extension."},
                    "output_format": {"type": "string",
                                     "enum": ["glb", "gltf", "obj", "stl", "ply", "off"]},
                    "center":    {"type": "boolean", "default": False,
                                  "description": "Translate centroid to origin."},
                    "normalize": {"type": "boolean", "default": False,
                                  "description": "Scale to unit cube."},
                    "faces":     {"type": "integer", "default": -1,
                                  "description": "Simplify to this face count. -1 = no change."},
                },
            },
        ),

        Tool(
            name="inspect_mesh",
            description=(
                "Return statistics about a 3D mesh file: vertex/face counts, "
                "watertightness, bounding box, volume, surface area."
            ),
            inputSchema={
                "type": "object",
                "required": ["mesh_path"],
                "properties": {
                    "mesh_path": {"type": "string", "description": "Path to the mesh file."},
                },
            },
        ),

        Tool(
            name="bake_texture",
            description=(
                "Project an image onto a mesh as vertex colours using spherical or "
                "planar UV projection. Returns a textured GLB."
            ),
            inputSchema={
                "type": "object",
                "required": ["mesh_path", "image_path"],
                "properties": {
                    "mesh_path":    {"type": "string"},
                    "image_path":   {"type": "string"},
                    "output_path":  {"type": "string"},
                    "texture_size": {"type": "integer", "default": 1024},
                    "projection":   {"type": "string", "default": "spherical",
                                    "enum": ["spherical", "planar"]},
                    "axis":         {"type": "string", "default": "z",
                                    "enum": ["x", "y", "z"]},
                },
            },
        ),

        Tool(
            name="remove_background",
            description=(
                "Remove the background from an image using BriaRMBG-1.4, "
                "returning a PNG with transparency."
            ),
            inputSchema={
                "type": "object",
                "required": ["image_path"],
                "properties": {
                    "image_path":  {"type": "string"},
                    "output_path": {"type": "string",
                                   "description": "Defaults to <stem>_nobg.png."},
                    "threshold":   {"type": "number", "default": 0.5,
                                   "description": "Foreground confidence threshold (0–1)."},
                },
            },
        ),

        Tool(
            name="render_turntable",
            description=(
                "Render a 360° turntable video (MP4/GIF) of a 3D mesh."
            ),
            inputSchema={
                "type": "object",
                "required": ["mesh_path"],
                "properties": {
                    "mesh_path":   {"type": "string"},
                    "output_path": {"type": "string", "description": "Default: turntable.gif"},
                    "frames":      {"type": "integer", "default": 36,
                                   "description": "Number of rotation frames (36 = 10° per frame)."},
                    "size":        {"type": "integer", "default": 512,
                                   "description": "Output image size (square)."},
                    "format":      {"type": "string", "default": "gif",
                                   "enum": ["gif", "mp4"]},
                },
            },
        ),

        Tool(
            name="repair_mesh",
            description=(
                "Attempt to repair a mesh: fill holes, remove duplicates, "
                "fix winding, remove degenerate faces."
            ),
            inputSchema={
                "type": "object",
                "required": ["mesh_path"],
                "properties": {
                    "mesh_path":   {"type": "string"},
                    "output_path": {"type": "string"},
                    "fill_holes":  {"type": "boolean", "default": True},
                    "fix_winding": {"type": "boolean", "default": True},
                },
            },
        ),
    ]


# ── Tool implementations ──────────────────────────────────────────────────────

@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent | ImageContent]:

    # ── generate_3d_from_image ────────────────────────────────────────────
    if name == "generate_3d_from_image":
        import torch
        from inference_triposg import run_triposg
        from PIL import Image as PILImage

        pipe, rmbg = _get_models()

        # resolve input
        if "image_base64" in arguments:
            data = base64.b64decode(arguments["image_base64"])
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                f.write(data)
                img_path = f.name
        else:
            img_path = arguments["image_path"]

        fmt      = arguments.get("output_format", "glb")
        out_path = arguments.get("output_path") or tempfile.mktemp(suffix=f".{fmt}")

        with torch.no_grad():
            mesh = run_triposg(
                pipe=pipe,
                image_input=img_path,
                rmbg_net=rmbg,
                seed=arguments.get("seed", 42),
                num_inference_steps=arguments.get("num_inference_steps", 50),
                guidance_scale=arguments.get("guidance_scale", 7.0),
                faces=arguments.get("faces", -1),
            )

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out_path)

        return [TextContent(
            type="text",
            text=(
                f"✅ 3D mesh generated successfully.\n"
                f"Output: {out_path}\n"
                f"Stats: {_mesh_stats(mesh)}"
            ),
        )]

    # ── generate_3d_from_scribble ─────────────────────────────────────────
    elif name == "generate_3d_from_scribble":
        import torch
        from inference_triposg_scribble import run_triposg_scribble

        pipe = _get_scribble_pipe()
        out_path = arguments.get("output_path") or tempfile.mktemp(suffix=".glb")

        with torch.no_grad():
            mesh = run_triposg_scribble(
                pipe=pipe,
                image_input=arguments["image_path"],
                prompt=arguments["prompt"],
                seed=arguments.get("seed", 42),
                num_inference_steps=arguments.get("num_inference_steps", 16),
                scribble_confidence=arguments.get("scribble_confidence", 0.4),
                prompt_confidence=arguments.get("prompt_confidence", 1.0),
            )

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out_path)

        return [TextContent(
            type="text",
            text=(
                f"✅ Scribble mesh generated.\n"
                f"Prompt: '{arguments['prompt']}'\n"
                f"Output: {out_path}\n"
                f"Stats: {_mesh_stats(mesh)}"
            ),
        )]

    # ── convert_mesh ─────────────────────────────────────────────────────
    elif name == "convert_mesh":
        from export_utils import export_mesh, load_mesh
        from inference_triposg import simplify_mesh

        in_path = arguments["input_path"]
        fmt     = arguments["output_format"]
        ext     = fmt if fmt.startswith(".") else f".{fmt}"
        out_path = arguments.get("output_path") or str(Path(in_path).with_suffix(ext))

        mesh = export_mesh(
            input_path=in_path,
            output_path=out_path,
            fmt=fmt,
            center=arguments.get("center", False),
            normalize=arguments.get("normalize", False),
        )

        faces = arguments.get("faces", -1)
        if faces > 0:
            mesh = simplify_mesh(mesh, faces)
            mesh.export(out_path)

        return [TextContent(
            type="text",
            text=f"✅ Converted to {out_path}\nStats: {_mesh_stats(mesh)}",
        )]

    # ── inspect_mesh ──────────────────────────────────────────────────────
    elif name == "inspect_mesh":
        import json
        from export_utils import inspect_mesh
        info = inspect_mesh(arguments["mesh_path"])
        return [TextContent(type="text", text=json.dumps(info, indent=2))]

    # ── bake_texture ──────────────────────────────────────────────────────
    elif name == "bake_texture":
        from texture_utils import bake_projection_texture
        out_path = arguments.get("output_path") or tempfile.mktemp(suffix=".glb")
        mesh = bake_projection_texture(
            mesh_path=arguments["mesh_path"],
            image_path=arguments["image_path"],
            texture_size=arguments.get("texture_size", 1024),
            projection=arguments.get("projection", "spherical"),
            projection_axis=arguments.get("axis", "z"),
            output_path=out_path,
        )
        return [TextContent(
            type="text",
            text=f"✅ Texture baked.\nOutput: {out_path}\nStats: {_mesh_stats(mesh)}",
        )]

    # ── remove_background ────────────────────────────────────────────────
    elif name == "remove_background":
        from image_process import auto_remove_background
        _, rmbg = _get_models()

        in_path  = arguments["image_path"]
        out_path = arguments.get("output_path") or str(
            Path(in_path).with_stem(Path(in_path).stem + "_nobg").with_suffix(".png")
        )
        threshold = arguments.get("threshold", 0.5)

        result = auto_remove_background(in_path, rmbg, threshold=threshold)
        result.save(out_path)

        return [TextContent(
            type="text",
            text=f"✅ Background removed.\nOutput: {out_path}",
        )]

    # ── render_turntable ─────────────────────────────────────────────────
    elif name == "render_turntable":
        from turntable_render import render_turntable
        out_path = arguments.get("output_path") or tempfile.mktemp(
            suffix=f".{arguments.get('format', 'gif')}"
        )
        render_turntable(
            mesh_path=arguments["mesh_path"],
            output_path=out_path,
            frames=arguments.get("frames", 36),
            size=arguments.get("size", 512),
            fmt=arguments.get("format", "gif"),
        )
        return [TextContent(
            type="text",
            text=f"✅ Turntable render saved to {out_path}",
        )]

    # ── repair_mesh ───────────────────────────────────────────────────────
    elif name == "repair_mesh":
        from mesh_repair import repair_mesh
        out_path = arguments.get("output_path") or tempfile.mktemp(suffix=".glb")
        mesh = repair_mesh(
            mesh_path=arguments["mesh_path"],
            output_path=out_path,
            fill_holes=arguments.get("fill_holes", True),
            fix_winding=arguments.get("fix_winding", True),
        )
        return [TextContent(
            type="text",
            text=(
                f"✅ Mesh repaired.\n"
                f"Output: {out_path}\n"
                f"Stats: {_mesh_stats(mesh)}"
            ),
        )]

    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

async def _run_stdio():
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


async def _run_sse(host: str, port: int):
    from aiohttp import web
    transport = SseServerTransport("/messages")

    async def handle_sse(request):
        async with transport.connect_sse(request.reader, request.writer) as (r, w):
            await server.run(r, w, server.create_initialization_options())

    app = web.Application()
    app.router.add_route("GET",  "/sse",      handle_sse)
    app.router.add_route("POST", "/messages", transport.handle_post_message)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    log.info(f"TripoSG MCP server running on http://{host}:{port}/sse")
    await asyncio.Event().wait()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="TripoSG MCP Server")
    p.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    if args.transport == "stdio":
        asyncio.run(_run_stdio())
    else:
        asyncio.run(_run_sse(args.host, args.port))
