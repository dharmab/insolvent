"""Inpainting with the LaMa model at the image's native resolution."""

import hashlib
import urllib.request
import warnings
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL_URL = (
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
)
MODEL_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"
MODEL_PATH = Path.home() / ".cache" / "insolvent" / "big-lama.pt"

# Largest crop side passed to the model. On an M4 GPU a 1024 px crop takes about 1.3 s;
# 2048 px crops are very slow. Larger painted areas are split into tiles.
MAX_SIDE = 1024
# Pixels of surrounding image given to the model on each side of a tile.
CONTEXT_PX = 160
# Strokes closer than this many pixels are filled together.
MERGE_DISTANCE_PX = 40
# The model requires each side to be a multiple of this.
PAD_MOD = 8

TILE_SIDE = MAX_SIDE - 2 * CONTEXT_PX


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_model() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, partial)
    actual = _md5(partial)
    if actual != MODEL_MD5:
        partial.unlink()
        raise RuntimeError(
            f"Model checksum mismatch: expected {MODEL_MD5}, got {actual}"
        )
    partial.rename(MODEL_PATH)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _model() -> torch.jit.ScriptModule:
    if not MODEL_PATH.exists():
        _download_model()
    # The model is published only as a TorchScript file. torch.jit.load works on
    # Python 3.14 but warns that TorchScript is unsupported there.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"`torch\.jit\.load` is not supported",
            category=FutureWarning,
        )
        return torch.jit.load(str(MODEL_PATH), map_location=_device()).eval()


def load_model() -> None:
    """Download (on first use) and load the model."""
    _model()


def _run_lama(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint an RGB uint8 image of any size. mask is uint8, 255 = hole."""
    h, w = mask.shape
    pad_h = -h % PAD_MOD
    pad_w = -w % PAD_MOD
    image_rgb = np.pad(image_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="reflect")

    device = _device()
    img = torch.from_numpy(image_rgb).permute(2, 0, 1)[None].float().div(255).to(device)
    msk = torch.from_numpy((mask > 127).astype(np.float32))[None, None].to(device)
    # Gradient mode is per thread, and each removal runs on a new thread.
    with torch.inference_mode():
        out = _model()(img, msk)[0].permute(1, 2, 0).cpu().numpy()
    out = np.clip(out * 255, 0, 255).astype(np.uint8)
    return out[:h, :w]


def _fill_tile(
    result: np.ndarray, remaining: np.ndarray, x0: int, y0: int, x1: int, y1: int
):
    """Fill the holes inside [x0, x1) x [y0, y1), using surrounding context.

    remaining marks holes not yet filled. Holes in this tile are cleared from it.
    """
    img_h, img_w = remaining.shape
    cx0 = max(0, x0 - CONTEXT_PX)
    cy0 = max(0, y0 - CONTEXT_PX)
    cx1 = min(img_w, x1 + CONTEXT_PX)
    cy1 = min(img_h, y1 + CONTEXT_PX)

    # Only holes inside the tile are written back.
    tile_mask = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    tile_mask[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = remaining[y0:y1, x0:x1]
    if not tile_mask.any():
        return

    # The model also receives unfilled holes outside the tile, so it does not treat
    # text in a neighboring tile as image content and extend it into this tile.
    crop = result[cy0:cy1, cx0:cx1]
    filled = _run_lama(crop, remaining[cy0:cy1, cx0:cx1])

    # Feather the edge so the patch blends into the original pixels.
    hard = tile_mask.astype(np.float32) / 255.0
    alpha = np.maximum(cv2.GaussianBlur(hard, (0, 0), 1.5), hard)[..., None]
    blended = filled.astype(np.float32) * alpha + crop.astype(np.float32) * (1 - alpha)
    result[cy0:cy1, cx0:cx1] = blended.astype(np.uint8)
    remaining[y0:y1, x0:x1] = 0


def _fill_region(
    result: np.ndarray, remaining: np.ndarray, x: int, y: int, w: int, h: int
):
    """Fill one group of strokes, split into tiles if it is larger than one model input."""
    cols = max(1, -(-w // TILE_SIDE))
    rows = max(1, -(-h // TILE_SIDE))
    tile_w = -(-w // cols)
    tile_h = -(-h // rows)
    for row in range(rows):
        for col in range(cols):
            x0 = x + col * tile_w
            y0 = y + row * tile_h
            x1 = min(x + w, x0 + tile_w)
            y1 = min(y + h, y0 + tile_h)
            _fill_tile(result, remaining, x0, y0, x1, y1)


def inpaint(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the masked area of an RGB uint8 image. mask is uint8 HxW, nonzero = remove."""
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    # Grow the mask slightly so anti-aliased text edges are also replaced.
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    result = image_rgb.copy()
    if not mask.any():
        return result

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MERGE_DISTANCE_PX, MERGE_DISTANCE_PX)
    )
    groups = cv2.dilate(mask, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(groups)
    remaining = mask.copy()
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        _fill_region(result, remaining, int(x), int(y), int(w), int(h))
    return result
