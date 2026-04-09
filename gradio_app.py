# -*- coding: utf-8 -*-
"""
gradio_app.py
Interactive web UI for TripoSG using Gradio.

Usage:
    python -m scripts.gradio_app [--host 0.0.0.0] [--port 7860] [--share]
"""

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

log = logging.getLogger("triposg.gradio")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Lazy model loading (load once on first request)
# ─────────────────────────────────────────────────────────────────────────────

_pipe = None
_rmbg_net = None
_pipe_scribble = None


def _ensure_models_loaded(device: str = "cuda", dtype: torch.dtype = torch.float16):
    global _pipe, _rmbg_net
    if _pipe is None or _rmbg_net is None:
        from inference_triposg import load_models
        _pipe, _rmbg_net = load_models(device=device, dtype=dtype)


def _ensure_scribble_loaded(device: str = "cuda", dtype: torch.dtype = torch.float16):
    global _pipe_scribble
    if _pipe_scribble is None:
        from huggingface_hub import snapshot_download
        from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline
        weights_dir = "pretrained_weights/TripoSG-scribble"
        snapshot_download(repo_id="VAST-AI/TripoSG-scribble", local_dir=weights_dir)
        _pipe_scribble = TripoSGScribblePipeline.from_pretrained(weights_dir).to(device, dtype)


# ─────────────────────────────────────────────────────────────────────────────
# Inference callbacks (called by Gradio)
# ─────────────────────────────────────────────────────────────────────────────

def infer_from_image(
    image,
    seed: int,
    num_steps: int,
    guidance_scale: float,
    faces: int,
) -> Tuple[Optional[str], str]:
    """Image-conditioned inference callback."""
    if image is None:
        return None, "⚠️ Please upload an image first."

    try:
        _ensure_models_loaded()
        from inference_triposg import run_triposg
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image) if not hasattr(image, "save") else image
        n_faces = int(faces) if faces > 0 else -1

        mesh = run_triposg(
            pipe=_pipe,
            image_input=pil_img,
            rmbg_net=_rmbg_net,
            seed=int(seed),
            num_inference_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            faces=n_faces,
        )

        # save to temp GLB
        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
            out_path = f.name
        mesh.export(out_path)

        stats = (
            f"✅ Done!  Vertices: {len(mesh.vertices):,}  "
            f"Faces: {len(mesh.faces):,}  "
            f"Watertight: {mesh.is_watertight}"
        )
        return out_path, stats

    except Exception as e:
        log.exception("infer_from_image failed")
        return None, f"❌ Error: {e}"


def infer_from_scribble(
    image,
    prompt: str,
    seed: int,
    num_steps: int,
    scribble_conf: float,
    prompt_conf: float,
) -> Tuple[Optional[str], str]:
    """Scribble + prompt inference callback."""
    if image is None:
        return None, "⚠️ Please upload a scribble image first."
    if not prompt.strip():
        return None, "⚠️ Please enter a text prompt describing the shape."

    try:
        _ensure_scribble_loaded()
        from inference_triposg_scribble import run_triposg_scribble
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image) if not hasattr(image, "save") else image

        mesh = run_triposg_scribble(
            pipe=_pipe_scribble,
            image_input=pil_img,
            prompt=prompt.strip(),
            seed=int(seed),
            num_inference_steps=int(num_steps),
            scribble_confidence=float(scribble_conf),
            prompt_confidence=float(prompt_conf),
        )

        with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as f:
            out_path = f.name
        mesh.export(out_path)

        stats = (
            f"✅ Done!  Vertices: {len(mesh.vertices):,}  "
            f"Faces: {len(mesh.faces):,}  "
            f"Watertight: {mesh.is_watertight}"
        )
        return out_path, stats

    except Exception as e:
        log.exception("infer_from_scribble failed")
        return None, f"❌ Error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI layout
# ─────────────────────────────────────────────────────────────────────────────

def build_ui():
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio is required for the web UI. Install with: pip install gradio")

    css = """
    #title { text-align: center; font-size: 2em; font-weight: bold; margin-bottom: 0.25em; }
    #subtitle { text-align: center; color: #666; margin-bottom: 1.5em; }
    .output-stats { font-family: monospace; font-size: 0.9em; }
    """

    with gr.Blocks(title="TripoSG — Image to 3D", css=css) as demo:

        gr.HTML("<div id='title'>🔺 TripoSG</div>")
        gr.HTML("<div id='subtitle'>High-Fidelity Image-to-3D Generation</div>")

        # ── Tab 1: Image → 3D ───────────────────────────────────────────────
        with gr.Tab("🖼️ Image → 3D"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(
                        label="Input Image",
                        type="numpy",
                        height=300,
                    )
                    with gr.Accordion("⚙️ Generation Settings", open=True):
                        seed        = gr.Slider(0, 9999, value=42, step=1,    label="Seed")
                        num_steps   = gr.Slider(10, 100, value=50, step=5,    label="Inference Steps")
                        guidance    = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="Guidance Scale")
                        faces       = gr.Slider(-1, 100000, value=-1, step=1000,
                                                label="Max Faces (-1 = unlimited)")
                    run_btn = gr.Button("🚀 Generate 3D Mesh", variant="primary")

                with gr.Column(scale=1):
                    mesh_output = gr.Model3D(label="Generated Mesh", height=400)
                    stats_box   = gr.Textbox(label="Stats", elem_classes="output-stats",
                                            interactive=False)
                    dl_btn      = gr.DownloadButton("⬇️ Download GLB")

            run_btn.click(
                fn=infer_from_image,
                inputs=[img_input, seed, num_steps, guidance, faces],
                outputs=[mesh_output, stats_box],
            )
            mesh_output.change(
                fn=lambda x: x,
                inputs=[mesh_output],
                outputs=[dl_btn],
            )

            gr.Examples(
                examples=[
                    ["assets/example_data/hjswed.png", 42, 50, 7.0, -1],
                ],
                inputs=[img_input, seed, num_steps, guidance, faces],
                label="Example Images",
            )

        # ── Tab 2: Scribble → 3D ────────────────────────────────────────────
        with gr.Tab("✏️ Scribble + Prompt → 3D"):
            with gr.Row():
                with gr.Column(scale=1):
                    scr_input = gr.Image(
                        label="Scribble / Sketch",
                        type="numpy",
                        height=300,
                    )
                    prompt_input = gr.Textbox(
                        label="Text Prompt",
                        placeholder="e.g. 'a cat with wings', 'a futuristic car'",
                        lines=2,
                    )
                    with gr.Accordion("⚙️ Scribble Settings", open=True):
                        scr_seed        = gr.Slider(0, 9999, value=42, step=1,    label="Seed")
                        scr_steps       = gr.Slider(4, 32, value=16, step=2,      label="Inference Steps")
                        scr_conf        = gr.Slider(0.0, 1.0, value=0.4, step=0.05,
                                                    label="Scribble Confidence (0.3–0.5 recommended)")
                        prompt_conf     = gr.Slider(0.0, 1.0, value=1.0, step=0.05,
                                                    label="Prompt Confidence")
                    scr_btn = gr.Button("🚀 Generate 3D Mesh", variant="primary")

                with gr.Column(scale=1):
                    scr_mesh_out  = gr.Model3D(label="Generated Mesh", height=400)
                    scr_stats     = gr.Textbox(label="Stats", elem_classes="output-stats",
                                              interactive=False)

            scr_btn.click(
                fn=infer_from_scribble,
                inputs=[scr_input, prompt_input, scr_seed, scr_steps, scr_conf, prompt_conf],
                outputs=[scr_mesh_out, scr_stats],
            )

        # ── Footer ──────────────────────────────────────────────────────────
        gr.HTML(
            "<div style='text-align:center;color:#888;font-size:0.85em;margin-top:1em'>"
            "TripoSG · <a href='https://arxiv.org/abs/2502.06608'>Paper</a> · "
            "<a href='https://huggingface.co/VAST-AI/TripoSG'>Model</a>"
            "</div>"
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TripoSG Gradio Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link.")
    parser.add_argument("--no-preload", action="store_true",
                        help="Lazy-load models on first request instead of at startup.")
    args = parser.parse_args()

    if not args.no_preload:
        log.info("Pre-loading models …")
        _ensure_models_loaded()

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
