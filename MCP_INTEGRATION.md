# TripoSG MCP Integration Guide

This guide explains how to connect TripoSG to any MCP-compatible AI host
(Claude Desktop, Cursor, VS Code Copilot, etc.).

---

## What is MCP?

[Model Context Protocol](https://modelcontextprotocol.io) (MCP) is an open
standard that lets AI assistants call external tools and services. By running
`mcp_server.py`, you expose TripoSG as a set of callable tools that any
MCP host can discover and invoke via natural language.

---

## Available Tools

| Tool | Description |
|---|---|
| `generate_3d_from_image` | Image → 3D GLB mesh |
| `generate_3d_from_scribble` | Sketch + text → 3D GLB mesh |
| `convert_mesh` | Convert between GLB / OBJ / STL / PLY / OFF |
| `inspect_mesh` | Get vertex count, faces, watertightness, volume |
| `bake_texture` | Project an image onto a mesh as vertex colours |
| `remove_background` | Remove background with BriaRMBG |
| `render_turntable` | 360° spin render → GIF or MP4 |
| `repair_mesh` | Fill holes, fix winding, remove degenerate faces |

---

## Setup: Claude Desktop (stdio transport)

1. **Install the MCP package**
   ```bash
   pip install mcp
   ```

2. **Edit your Claude Desktop config**

   - **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
   - **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

   Add the `triposg` server entry:

   ```json
   {
     "mcpServers": {
       "triposg": {
         "command": "python",
         "args": ["/absolute/path/to/triposg/mcp_server.py"],
         "env": {
           "TRIPOSG_DEVICE": "cuda",
           "TRIPOSG_WEIGHTS": "/absolute/path/to/pretrained_weights/TripoSG",
           "RMBG_WEIGHTS": "/absolute/path/to/pretrained_weights/RMBG-1.4"
         }
       }
     }
   }
   ```

3. **Restart Claude Desktop**. The TripoSG tools will appear in the 🔧 menu.

4. **Try it**:
   > "Generate a 3D mesh from `/images/cat.png` and save it to `/meshes/cat.glb`"

---

## Setup: SSE transport (network / Docker)

Use SSE transport when the MCP server runs on a different machine or inside Docker.

1. **Start the server**
   ```bash
   # Local
   python mcp_server.py --transport sse --host 0.0.0.0 --port 8765

   # Docker
   docker compose up mcp
   ```

2. **Configure the MCP host** to connect to `http://localhost:8765/sse`
   (exact config varies by host — check your host's MCP documentation).

---

## Setup: Cursor / VS Code

Add to your workspace `.cursor/mcp.json` or VS Code `settings.json`:

```json
{
  "mcp": {
    "servers": {
      "triposg": {
        "url": "http://localhost:8765/sse"
      }
    }
  }
}
```

---

## Example prompts (once connected)

```
Generate a 3D model of the dragon in /images/dragon.png with 10,000 faces.

Turn my sketch at /sketches/chair.png into a 3D chair mesh using the prompt
"a minimalist wooden chair".

Inspect the mesh at /meshes/output.glb and tell me if it's watertight.

Convert /meshes/output.glb to OBJ format.

Repair the broken mesh at /meshes/broken.glb and fill all holes.

Remove the background from /images/product.jpg.

Render a 360° turntable GIF of /meshes/cat.glb with 48 frames.
```

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `TRIPOSG_DEVICE` | `cuda` | PyTorch device (`cuda` or `cpu`) |
| `TRIPOSG_WEIGHTS` | `pretrained_weights/TripoSG` | Path to TripoSG weights |
| `RMBG_WEIGHTS` | `pretrained_weights/RMBG-1.4` | Path to RMBG weights |
| `TRIPOSG_SCRIBBLE_WEIGHTS` | `pretrained_weights/TripoSG-scribble` | Path to scribble weights |

---

## REST API (alternative to MCP)

The `server.py` FastAPI server provides HTTP endpoints for the same tools:

```bash
python server.py --host 0.0.0.0 --port 8000
# Open http://localhost:8000/docs for interactive Swagger UI
```

Example curl:
```bash
# Generate mesh from image
curl -X POST http://localhost:8000/generate/image \
  -F "image=@cat.png" \
  -F "faces=10000" \
  -o cat.glb

# Inspect mesh
curl -X POST http://localhost:8000/inspect \
  -F "mesh=@cat.glb"

# Convert to OBJ
curl -X POST http://localhost:8000/convert \
  -F "mesh=@cat.glb" \
  -F "output_format=obj" \
  -o cat.obj
```

---

## Security note

The stdio transport is local-only and safe for personal use. If you expose the
SSE or REST server on a public network, add authentication (API keys, OAuth, or
a reverse proxy with TLS + basic auth).
