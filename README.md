# TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models

<div align="center">

[![Project Page](https://img.shields.io/badge/🏠-Project%20Page-blue.svg)](https://yg256li.github.io/TripoSG-Page/)
[![Paper](https://img.shields.io/badge/📑-Paper-green.svg)](https://arxiv.org/abs/2502.06608)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-TripoSG-yellow.svg)](https://huggingface.co/VAST-AI/TripoSG)
[![Online Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-TripoSG-blue)](https://huggingface.co/spaces/VAST-AI/TripoSG)
[![Online Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-TripoSG%20scribble-blue)](https://huggingface.co/spaces/VAST-AI/TripoSG-scribble)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-orange.svg)](https://developer.nvidia.com/cuda-toolkit)

**By [Tripo](https://www.tripo3d.ai)**

</div>

![teaser](assets/doc/triposg_teaser.png)

TripoSG is an advanced high-fidelity, high-quality, and high-generalizability image-to-3D generation foundation model. It leverages large-scale rectified flow transformers, hybrid supervised training, and a high-quality dataset to achieve state-of-the-art performance in 3D shape generation.

---

## 📋 Table of Contents

- [Key Features](#-key-features)
- [Technical Highlights](#-technical-highlights)
- [Updates](#-updates)
- [Installation](#-installation)
  - [Docker Setup](#docker-setup)
  - [Conda Setup](#conda-setup)
- [Quick Start](#-quick-start)
  - [Single Image → 3D](#single-image--3d)
  - [Scribble + Prompt → 3D](#scribble--prompt--3d)
  - [Batch Processing](#batch-processing)
  - [Web UI (Gradio)](#web-ui-gradio)
- [Advanced Usage](#-advanced-usage)
  - [Mesh Simplification](#mesh-simplification)
  - [Export Formats](#export-formats)
  - [VAE Inference](#vae-inference)
  - [Texture Baking](#texture-baking)
  - [Config File Usage](#config-file-usage)
- [API Reference](#-api-reference)
- [System Requirements](#-system-requirements)
- [Performance Benchmarks](#-performance-benchmarks)
- [Tips & Tricks](#-tips--tricks)
- [Troubleshooting](#-troubleshooting)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **High-Fidelity Generation** | Sharp geometric features, fine surface details, and complex structures |
| **Semantic Consistency** | Generated shapes accurately reflect input image semantics and appearance |
| **Strong Generalization** | Handles photorealistic images, cartoons, and sketches equally well |
| **Robust Performance** | Creates coherent shapes even for challenging inputs with complex topology |
| **Batch Processing** | Process entire directories of images with a single command |
| **Multiple Export Formats** | Export to GLB, OBJ, STL, PLY, and more |
| **Gradio Web UI** | Interactive browser-based interface for easy experimentation |
| **Configurable Pipeline** | YAML/JSON config files for reproducible runs |
| **Scribble Mode** | Fast shape prototyping from hand-drawn sketches + text prompts |

---

## 🔬 Technical Highlights

- **Large-Scale Rectified Flow Transformer**: Combines RF's linear trajectory modeling with transformer architecture for stable, efficient training at 1.5B parameters
- **Advanced VAE Architecture**: Uses Signed Distance Functions (SDFs) with hybrid supervision combining SDF loss, surface normal guidance, and eikonal loss; trained on 2048 latent tokens
- **High-Quality Dataset**: Trained on 2 million meticulously curated Image-SDF pairs, ensuring superior output quality
- **Efficient Scaling**: Implements architecture optimizations for high performance even at smaller model scales
- **Hierarchical Octree Decoding**: Multi-resolution geometry extraction for high-quality mesh surfaces
- **Flash VAE Decoder**: Accelerated decoding using the FlashVDM architecture for faster inference

---

## 🔥 Updates

| Date | Update |
|---|---|
| **2025-04** | Released TripoSG-scribble — CFG-distilled 512-token model for fast shape prototyping from scribble + prompt |
| **2025-04** | Added batch inference script, Gradio web UI, multi-format export, and config file support |
| **2025-03** | Initial release of TripoSG 1.5B rectified flow model and VAE with inference code and interactive demo |

---

## 🔨 Installation

### Docker Setup

The easiest way to get started with all dependencies pre-installed:

```bash
# Pull and run the Docker image
docker pull vastai/triposg:latest
docker run --gpus all -it -p 7860:7860 -v $(pwd)/output:/workspace/output vastai/triposg:latest
```

Or build from the provided Dockerfile:

```bash
docker build -t triposg .
docker run --gpus all -it -p 7860:7860 vastai/triposg
```

### Conda Setup

**Step 1:** Clone the repository

```bash
git clone https://github.com/VAST-AI-Research/TripoSG.git
cd TripoSG
```

**Step 2:** Create and activate a conda environment

```bash
conda create -n tripoSG python=3.10
conda activate tripoSG
```

**Step 3:** Install PyTorch (select your CUDA version)

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

**Step 4:** Install all dependencies

```bash
pip install -r requirements.txt
```

**Step 5 (optional):** Install VAE encoder support

```bash
pip install torch-cluster
# Then uncomment Line 15 in triposg/models/autoencoders/autoencoder_kl_triposg.py
```

---

## 💡 Quick Start

### Single Image → 3D

Generate a 3D mesh from any image:

```bash
python -m scripts.inference_triposg \
  --image-input assets/example_data/hjswed.png \
  --output-path ./output.glb
```

With all options:

```bash
python -m scripts.inference_triposg \
  --image-input assets/example_data/hjswed.png \
  --output-path ./output.glb \
  --seed 42 \
  --num-inference-steps 50 \
  --guidance-scale 7.0 \
  --faces 10000 \
  --output-format glb
```

### Scribble + Prompt → 3D

Generate from a hand-drawn sketch and text description:

```bash
python -m scripts.inference_triposg_scribble \
  --image-input assets/example_scribble_data/cat_with_wings.png \
  --prompt "a cat with wings" \
  --scribble-conf 0.3 \
  --output-path output.glb
```

With additional options:

```bash
python -m scripts.inference_triposg_scribble \
  --image-input sketch.png \
  --prompt "a futuristic car" \
  --scribble-conf 0.4 \
  --prompt-conf 1.0 \
  --num-inference-steps 16 \
  --seed 123 \
  --output-path car.glb
```

### Batch Processing

Process an entire directory of images at once:

```bash
# Process all images in a folder
python -m scripts.batch_inference \
  --input-dir ./images/ \
  --output-dir ./meshes/ \
  --faces 5000 \
  --workers 1

# With a glob pattern
python -m scripts.batch_inference \
  --input-dir ./images/ \
  --pattern "*.jpg" \
  --output-dir ./meshes/
```

### Web UI (Gradio)

Launch the interactive web interface:

```bash
python -m scripts.gradio_app
# Then open http://localhost:7860 in your browser
```

With custom host/port:

```bash
python -m scripts.gradio_app --host 0.0.0.0 --port 7860 --share
```

### Config File Usage

Use a YAML config for reproducible runs:

```yaml
# config.yaml
seed: 42
num_inference_steps: 50
guidance_scale: 7.0
faces: 10000
output_format: glb
triposg_weights: pretrained_weights/TripoSG
rmbg_weights: pretrained_weights/RMBG-1.4
```

```bash
python -m scripts.inference_triposg \
  --config config.yaml \
  --image-input my_image.png \
  --output-path output.glb
```

---

## 🛠 Advanced Usage

### Mesh Simplification

Control output mesh complexity:

```bash
# Limit to 5,000 faces (good for real-time use)
python -m scripts.inference_triposg --image-input img.png --faces 5000 --output-path low_poly.glb

# High detail, 50,000 faces
python -m scripts.inference_triposg --image-input img.png --faces 50000 --output-path high_detail.glb

# No simplification (raw output, typically 200k–500k faces)
python -m scripts.inference_triposg --image-input img.png --faces -1 --output-path full_res.glb
```

### Export Formats

Export to various 3D formats using the export utility:

```bash
# Export to OBJ + MTL
python -m scripts.export_utils --input output.glb --format obj --output-path mesh.obj

# Export to STL for 3D printing
python -m scripts.export_utils --input output.glb --format stl --output-path mesh.stl

# Export to PLY point cloud
python -m scripts.export_utils --input output.glb --format ply --output-path mesh.ply

# Export to FBX (requires fbx-python)
python -m scripts.export_utils --input output.glb --format fbx --output-path mesh.fbx
```

Supported formats: `.glb`, `.gltf`, `.obj`, `.stl`, `.ply`, `.off`, `.3mf`

### VAE Inference

Run the full encode → decode pipeline using surface point clouds:

```bash
python -m scripts.inference_vae \
  --surface-input assets/example_data_point/surface_point_demo.npy \
  --output-path vae_output.glb
```

> **Note:** Requires uncommenting Line 15 in `triposg/models/autoencoders/autoencoder_kl_triposg.py` and installing `torch-cluster`.

### Texture Baking

Bake image colors onto the generated mesh surface:

```bash
python -m scripts.texture_utils \
  --mesh output.glb \
  --image source_image.png \
  --output textured.glb \
  --texture-size 1024
```

### Python API

Use TripoSG directly in your Python code:

```python
import torch
import numpy as np
from huggingface_hub import snapshot_download
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
from briarmbg import BriaRMBG
from image_process import prepare_image
from inference_triposg import run_triposg

device = "cuda"
dtype = torch.float16

# Download weights (only needed once)
snapshot_download("VAST-AI/TripoSG", local_dir="pretrained_weights/TripoSG")
snapshot_download("briaai/RMBG-1.4", local_dir="pretrained_weights/RMBG-1.4")

# Load models
rmbg_net = BriaRMBG.from_pretrained("pretrained_weights/RMBG-1.4").to(device).eval()
pipe = TripoSGPipeline.from_pretrained("pretrained_weights/TripoSG").to(device, dtype)

# Generate mesh
mesh = run_triposg(
    pipe=pipe,
    image_input="my_image.png",
    rmbg_net=rmbg_net,
    seed=42,
    num_inference_steps=50,
    guidance_scale=7.0,
    faces=10000,
)

# Export
mesh.export("output.glb")
print(f"Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
```

---

## 📚 API Reference

### `run_triposg`

```python
def run_triposg(
    pipe: TripoSGPipeline,
    image_input: Union[str, Image.Image],
    rmbg_net: BriaRMBG,
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.0,
    faces: int = -1,
) -> trimesh.Trimesh
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `pipe` | `TripoSGPipeline` | — | Loaded TripoSG pipeline |
| `image_input` | `str \| PIL.Image` | — | Path to image or PIL Image object |
| `rmbg_net` | `BriaRMBG` | — | Background removal model |
| `seed` | `int` | `42` | Random seed for reproducibility |
| `num_inference_steps` | `int` | `50` | Number of diffusion steps (more = better quality, slower) |
| `guidance_scale` | `float` | `7.0` | CFG guidance scale (higher = more faithful to image) |
| `faces` | `int` | `-1` | Target face count after simplification; `-1` = no simplification |

### `run_triposg_scribble`

```python
def run_triposg_scribble(
    pipe: TripoSGScribblePipeline,
    image_input: Union[str, Image.Image],
    prompt: str,
    seed: int = 42,
    num_inference_steps: int = 16,
    scribble_confidence: float = 0.4,
    prompt_confidence: float = 1.0,
) -> trimesh.Trimesh
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `pipe` | `TripoSGScribblePipeline` | — | Loaded scribble pipeline |
| `image_input` | `str \| PIL.Image` | — | Path to scribble image or PIL Image |
| `prompt` | `str` | — | Text description of the desired shape |
| `seed` | `int` | `42` | Random seed |
| `num_inference_steps` | `int` | `16` | Diffusion steps (16 is fast and usually sufficient) |
| `scribble_confidence` | `float` | `0.4` | How strongly the scribble guides shape (0–1); 0.3–0.5 recommended |
| `prompt_confidence` | `float` | `1.0` | How strongly the text prompt guides shape (0–1) |

---

## 💻 System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU VRAM | 8 GB | 16 GB+ |
| System RAM | 16 GB | 32 GB+ |
| CUDA Version | 11.8 | 12.1+ |
| Python | 3.10 | 3.10 |
| Storage | 20 GB | 50 GB+ |

**Tested GPUs:** RTX 3080, RTX 3090, RTX 4090, A100, H100

> TripoSG requires a CUDA-enabled GPU. CPU-only inference is not currently supported.

---

## 📊 Performance Benchmarks

| Setting | GPU | Inference Time | VRAM |
|---|---|---|---|
| 50 steps, full res | RTX 4090 | ~25s | ~10 GB |
| 50 steps, full res | A100 80GB | ~18s | ~10 GB |
| 50 steps, 10k faces | RTX 4090 | ~27s | ~10 GB |
| 16 steps (scribble) | RTX 4090 | ~8s | ~8 GB |
| 50 steps, full res | RTX 3090 | ~45s | ~12 GB |

---

## 📝 Tips & Tricks

**Image Quality**
- Use high-contrast images with clean backgrounds for best results; RMBG-1.4 handles most backgrounds automatically
- Center the object in the frame with minimal clutter around it
- Square images work best; non-square inputs are automatically padded

**Generation Quality**
- Increase `--num-inference-steps` to 75–100 for more detailed geometry
- A `--guidance-scale` of 5.0–9.0 gives the best trade-off between fidelity and diversity
- Try different seeds if the first result is unsatisfactory — results can vary significantly

**Scribble Mode**
- `--scribble-conf` of 0.3–0.5 works best for hand-drawn sketches
- More detailed scribbles → higher confidence values
- Use descriptive prompts that match your scribble's intent

**Mesh Simplification**
- `--faces 5000` is good for game assets or real-time rendering
- `--faces 50000` preserves most surface detail
- Omit `--faces` or use `-1` for maximum quality (3D printing, offline rendering)

**Performance**
- Use `torch.float16` (default) for best GPU memory efficiency
- Process images in batches using `batch_inference.py` to amortize model load time
- The RMBG and TripoSG models stay loaded between batch items when using batch mode

---

## 🔧 Troubleshooting

### CUDA Out of Memory

```bash
# Reduce inference steps
python -m scripts.inference_triposg --image-input img.png --num-inference-steps 25

# Use face limit to skip mesh post-processing
python -m scripts.inference_triposg --image-input img.png --faces 5000
```

If OOM persists, try clearing cache between runs:
```python
import torch; torch.cuda.empty_cache()
```

### "invalid image" Error

This usually means the image has no detectable foreground, is pure black, or the alpha channel is corrupt.
- Try a different image, or pre-remove the background manually before running
- Check that the image path is correct and the file is readable

### Mesh Has Holes or Artifacts

- Increase `--num-inference-steps` (try 75)
- Try a different `--seed`
- Ensure the input image clearly shows the object from a single viewpoint
- Complex transparent or reflective objects (glass, mirrors) are harder to reconstruct

### Slow Download of Pretrained Weights

Weights are automatically downloaded from Hugging Face on first run. To pre-download manually:

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('VAST-AI/TripoSG', local_dir='pretrained_weights/TripoSG')
snapshot_download('briaai/RMBG-1.4', local_dir='pretrained_weights/RMBG-1.4')
"
```

Or set `HF_HUB_OFFLINE=1` to use already-cached weights without network access.

### ImportError: No module named 'diso'

```bash
pip install diso
```

### pymeshlab Not Found

```bash
pip install pymeshlab
```

---

## 📚 Citation

If you use TripoSG in your research, please cite:

```bibtex
@article{li2025triposg,
  title={TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models},
  author={Li, Yangguang and Zou, Zi-Xin and Liu, Zexiang and Wang, Dehu and Liang, Yuan
          and Yu, Zhipeng and Liu, Xingchao and Guo, Yuan-Chen and Liang, Ding
          and Ouyang, Wanli and others},
  journal={arXiv preprint arXiv:2502.06608},
  year={2025}
}
```

---

## ⭐ Acknowledgements

We would like to thank the following open-source projects and research works that made TripoSG possible:

- [DINOv2](https://github.com/facebookresearch/dinov2) — powerful visual features for image conditioning
- [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) — background removal preprocessing
- [🤗 Diffusers](https://github.com/huggingface/diffusers) — excellent diffusion model framework
- [HunyuanDiT](https://github.com/Tencent/HunyuanDiT) — DiT architecture reference
- [FlashVDM](https://github.com/Tencent/FlashVDM) — fast vecset decoder
- [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) — 3D shape representation
- [trimesh](https://trimsh.org/) — mesh I/O and processing
- [pymeshlab](https://pymeshlab.readthedocs.io/) — mesh simplification

We are grateful to the broader research community for their open exploration and contributions to the field of 3D generation.

---

## 📄 License

This project is released under the [Apache 2.0 License](LICENSE).
