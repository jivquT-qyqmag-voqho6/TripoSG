# -*- coding: utf-8 -*-
"""
image_process.py
Image loading, background removal, and pre-processing utilities for TripoSG.
"""

import logging
import os
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from skimage.measure import label
from skimage.morphology import remove_small_objects
from torchvision import transforms

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Bounding-box helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_bounding_box(gray_image: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Return (x, y, w, h) of the tightest axis-aligned bounding box around all
    non-zero pixels in *gray_image*.
    """
    _, binary_image = cv2.threshold(gray_image, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        h, w = gray_image.shape[:2]
        return 0, 0, w, h
    max_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour)
    return x, y, w, h


def expand_bbox(
    x: int, y: int, w: int, h: int,
    img_w: int, img_h: int,
    margin: float = 0.05,
) -> Tuple[int, int, int, int]:
    """Expand a bounding box by a fractional margin, clamped to image bounds."""
    dx = int(w * margin)
    dy = int(h * margin)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(img_w, x + w + dx)
    y1 = min(img_h, y + h + dy)
    return x0, y0, x1 - x0, y1 - y0


# ─────────────────────────────────────────────────────────────────────────────
# Alpha / foreground helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_valid_alpha(alpha: Union[np.ndarray, torch.Tensor], min_ratio: float = 0.01) -> bool:
    """Return True if *alpha* has both near-zero and near-max pixels (i.e. real RGBA)."""
    bins = 20
    if isinstance(alpha, np.ndarray):
        hist = cv2.calcHist([alpha], [0], None, [bins], [0, 256])
    else:
        hist = torch.histc(alpha, bins=bins, min=0, max=1)
    min_hist_val = alpha.shape[0] * alpha.shape[1] * min_ratio
    return bool(hist[0] >= min_hist_val and hist[-1] >= min_hist_val)


def clean_alpha_mask(alpha: np.ndarray, min_size: int = 200) -> np.ndarray:
    """
    Binarise an alpha mask with Otsu's threshold, then remove small connected
    components.

    Returns a uint8 mask with values 0 or 255.
    """
    _, binary = cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    labeled = label(binary)
    cleaned = remove_small_objects(labeled, min_size=min_size)
    return (cleaned > 0).astype(np.uint8) * 255


def rmbg_predict(rmbg_net, rgb_tensor: torch.Tensor) -> torch.Tensor:
    """
    Run BriaRMBG on a (3, H, W) float32 GPU tensor in [0, 1].
    Returns a (1, H, W) foreground-probability tensor in [0, 1].
    """
    normalized = TF.normalize(rgb_tensor, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]).unsqueeze(0)
    result = rmbg_net(normalized)
    return result[0][0]


# ─────────────────────────────────────────────────────────────────────────────
# Main image loader
# ─────────────────────────────────────────────────────────────────────────────

def load_image(
    img_path: str,
    bg_color: Optional[np.ndarray] = None,
    rmbg_net=None,
    padding_ratio: float = 0.1,
    max_size: int = 2000,
) -> Union[torch.Tensor, str]:
    """
    Load an image from disk, remove the background, crop to the foreground,
    pad to a square, and composite over *bg_color*.

    Args:
        img_path:      Path to the input image (supports 1-, 3-, 4-channel).
        bg_color:      Background colour as a (3,) float32 array in [0, 1].
                       Defaults to white [1, 1, 1].
        rmbg_net:      BriaRMBG model for background removal when no alpha is present.
        padding_ratio: Fractional padding added around the cropped foreground.
        max_size:      Longest edge is resized to this value if the image is larger.

    Returns:
        A (3, H, W) float32 CUDA tensor in [0, 1], or an error string.
    """
    if bg_color is None:
        bg_color = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    # ── read file ──────────────────────────────────────────────────────────
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return f"invalid image path: {img_path}"

    # ── downscale if necessary ─────────────────────────────────────────────
    height, width = img.shape[:2]
    scale = max_size / max(height, width)
    if scale < 1.0:
        new_size = (int(width * scale), int(height * scale))
        img = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        height, width = img.shape[:2]

    # ── normalise bit depth ────────────────────────────────────────────────
    if img.dtype != np.uint8:
        img = (img * (255.0 / np.iinfo(img.dtype).max)).astype(np.uint8)

    # ── split into rgb + alpha ─────────────────────────────────────────────
    num_channels = 1 if img.ndim == 2 else img.shape[2]
    alpha: Optional[np.ndarray] = None
    alpha_gpu: Optional[torch.Tensor] = None

    if num_channels == 1:
        rgb_image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif num_channels == 3:
        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif num_channels == 4:
        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        b, g, r, a_ch = cv2.split(img)
        if is_valid_alpha(a_ch):
            alpha = a_ch
            alpha_gpu = torch.from_numpy(alpha).cuda().float().unsqueeze(0) / 255.0
    else:
        return f"invalid image: unsupported channel count ({num_channels})"

    rgb_gpu = torch.from_numpy(rgb_image).cuda().float().permute(2, 0, 1) / 255.0

    # ── background removal via RMBG if no valid alpha ──────────────────────
    if alpha is None:
        if rmbg_net is None:
            return "no alpha channel found and no rmbg_net provided"

        resize_1024 = transforms.Resize((1024, 1024), antialias=True)
        rgb_1024 = resize_1024(rgb_gpu)

        max_val = rgb_1024.flatten().max()
        if max_val < 1e-3:
            return "invalid image: pure black image"

        alpha_pred = rmbg_predict(rmbg_net, rgb_1024)           # (1, 1024, 1024)
        alpha_pred = alpha_pred.squeeze(0)

        # normalise to [0, 1]
        ma, mi = alpha_pred.max(), alpha_pred.min()
        alpha_pred = (alpha_pred - mi) / (ma - mi + 1e-8)

        # restore to original resolution
        resize_orig = transforms.Resize((height, width), antialias=True)
        alpha_pred = resize_orig(alpha_pred.unsqueeze(0)).squeeze(0)

        # binarise on CPU, remove noise
        alpha_uint8 = (alpha_pred * 255).to(torch.uint8).cpu().numpy()
        alpha = clean_alpha_mask(alpha_uint8)
        alpha_gpu = torch.from_numpy((alpha > 0).astype(np.float32)).cuda().unsqueeze(0)

        x, y, w, h = find_bounding_box(alpha)
    else:
        # derive bounding box from provided alpha
        rows, cols = np.where(alpha > 0)
        if rows.size == 0 or cols.size == 0:
            raise ValueError("Input image has an empty alpha channel (all transparent).")
        x, y = int(cols.min()), int(rows.min())
        w = int(cols.max()) - x + 1
        h = int(rows.max()) - y + 1

    if np.all(alpha == 0):
        raise ValueError("Input image is fully transparent after alpha processing.")

    # ── composite over background colour ──────────────────────────────────
    bg_scalar = bg_color[0]
    bg_tensor = (
        torch.from_numpy(bg_color).float().cuda()
        .view(3, 1, 1)
        .expand(3, rgb_gpu.shape[1], rgb_gpu.shape[2])
    )
    composited = rgb_gpu * alpha_gpu + bg_tensor * (1.0 - alpha_gpu)

    # ── crop to foreground + square-pad ───────────────────────────────────
    cropped = composited[:, y : y + h, x : x + w]

    if w >= h:
        pad_lr = int(w * padding_ratio)
        pad_tb = int(pad_lr + (w - h) / 2)
    else:
        pad_tb = int(h * padding_ratio)
        pad_lr = int(pad_tb + (h - w) / 2)

    padded = F.pad(
        cropped,
        pad=(pad_lr, pad_lr, pad_tb, pad_tb),
        mode="constant",
        value=bg_scalar,
    )
    return padded


# ─────────────────────────────────────────────────────────────────────────────
# High-level prepare function
# ─────────────────────────────────────────────────────────────────────────────

def prepare_image(
    image_path: Union[str, Image.Image],
    bg_color: Optional[np.ndarray] = None,
    rmbg_net=None,
    padding_ratio: float = 0.1,
    output_size: Optional[int] = None,
) -> Optional[Image.Image]:
    """
    Full pre-processing pipeline: load → remove BG → crop → pad → PIL Image.

    Args:
        image_path:   Path to an image file, or a PIL Image (saved to a tmp file).
        bg_color:     Background colour float32 array (3,) in [0, 1].
        rmbg_net:     BriaRMBG background-removal network.
        padding_ratio: Fractional padding around the foreground crop.
        output_size:  If set, resize the output PIL image to (output_size, output_size).

    Returns:
        A PIL Image ready for the TripoSG pipeline, or None on failure.
    """
    if bg_color is None:
        bg_color = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    # ── handle PIL input ───────────────────────────────────────────────────
    _tmp_path = None
    if isinstance(image_path, Image.Image):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            _tmp_path = f.name
        image_path.save(_tmp_path)
        image_path = _tmp_path

    if not os.path.isfile(image_path):
        log.error(f"prepare_image: file not found: {image_path}")
        return None

    result = load_image(image_path, bg_color=bg_color, rmbg_net=rmbg_net,
                        padding_ratio=padding_ratio)

    # clean up temp file
    if _tmp_path and os.path.exists(_tmp_path):
        os.unlink(_tmp_path)

    if isinstance(result, str):
        log.error(f"prepare_image error: {result}")
        return None

    # ── tensor → PIL ───────────────────────────────────────────────────────
    img_np = result.permute(1, 2, 0).cpu().numpy()
    img_uint8 = (img_np * 255).clip(0, 255).astype(np.uint8)
    img_pil = Image.fromarray(img_uint8)

    if output_size is not None:
        img_pil = img_pil.resize((output_size, output_size), Image.LANCZOS)

    return img_pil


# ─────────────────────────────────────────────────────────────────────────────
# Extra utilities
# ─────────────────────────────────────────────────────────────────────────────

def resize_to_square(img: Image.Image, size: int = 512, bg: Tuple = (255, 255, 255)) -> Image.Image:
    """
    Resize-with-letterbox: fit *img* into a (size × size) canvas without cropping.

    Args:
        img:  Input PIL Image.
        size: Output canvas size.
        bg:   Background fill colour.

    Returns:
        PIL Image of size (size, size).
    """
    img = img.convert("RGB")
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), color=bg)
    offset_x = (size - new_w) // 2
    offset_y = (size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def pil_to_tensor(img: Image.Image, device: str = "cuda") -> torch.Tensor:
    """Convert a PIL RGB Image to a (3, H, W) float32 tensor in [0, 1]."""
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a (3, H, W) or (H, W, 3) float32 tensor in [0, 1] to a PIL Image."""
    if tensor.dim() == 3 and tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)
    arr = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def auto_remove_background(
    image: Union[str, Image.Image],
    rmbg_net,
    threshold: float = 0.5,
    bg_color: Tuple = (255, 255, 255),
) -> Image.Image:
    """
    Standalone background-removal helper. Returns a PIL RGBA Image with the
    background replaced by *bg_color*.

    Args:
        image:     Path to image, or PIL Image.
        rmbg_net:  BriaRMBG model.
        threshold: Foreground probability threshold (0–1).
        bg_color:  Background RGBA tuple.
    """
    if isinstance(image, str):
        pil = Image.open(image).convert("RGB")
    else:
        pil = image.convert("RGB")

    tensor = pil_to_tensor(pil)
    alpha_pred = rmbg_predict(rmbg_net, tensor).squeeze(0)

    # restore to original resolution
    h, w = tensor.shape[1], tensor.shape[2]
    alpha_pred = F.interpolate(
        alpha_pred.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear"
    ).squeeze()

    mask = (alpha_pred > threshold).float()

    # composite
    bg = torch.ones_like(tensor)
    for c, v in enumerate([x / 255.0 for x in bg_color[:3]]):
        bg[c] = v

    composited = tensor * mask + bg * (1.0 - mask)
    alpha_uint8 = (mask.cpu().numpy() * 255).astype(np.uint8)

    rgb_out = tensor_to_pil(composited)
    result = rgb_out.convert("RGBA")
    result.putalpha(Image.fromarray(alpha_uint8))
    return result
