"""Convert a freehand canvas drawing into the 64 features the models expect.

The UCI "Optical Recognition of Handwritten Digits" images were made like this:
each digit was cropped to its bounding box, scaled to a 32x32 bitmap, and split
into 4x4 blocks. Each block holds the number of ink pixels (0..16). That gives an
8x8 image with 64 values between 0 and 16. The notebook then divides by 16.

We follow the same steps for a canvas drawing:
  1. grayscale   -> ink = brightness (white stroke on black canvas)
  2. crop        -> bounding box of the ink (removes position differences)
  3. scale+center-> fit the longer side to 32 px, keep aspect ratio, centre in 32x32
  4. 4x4 blocks  -> average each 4x4 block, multiply by 16 (ink count 0..16)
  5. / 16        -> the same normalisation used in training (values 0..1)
"""
import numpy as np
from PIL import Image

INK_THRESHOLD = 0.08   # a pixel counts as ink if its brightness is above 8%
SIZE = 32              # intermediate bitmap size used by the UCI dataset
BLOCK = 4              # 32 / 4 = 8


def canvas_to_gray(image_data: np.ndarray) -> np.ndarray:
    """RGBA canvas array (H, W, 4) -> float grayscale (H, W) in 0..1, ink = 1."""
    arr = np.asarray(image_data, dtype=np.float32)
    if arr.ndim == 3:
        rgb = arr[..., :3].mean(axis=2)
        # The canvas has an opaque black background, so brightness is enough.
        gray = rgb / 255.0
    else:
        gray = arr / 255.0
    return np.clip(gray, 0.0, 1.0)


def gray_to_features(gray: np.ndarray):
    """Grayscale ink image (0..1) -> (features, steps).

    features: array of shape (1, 64), values 0..1 (already divided by 16).
    steps:    dict of the intermediate images, used for display in the app.
    Returns (None, steps) if the canvas is empty.
    """
    steps = {"gray": gray}
    ys, xs = np.where(gray > INK_THRESHOLD)
    if len(ys) == 0:
        return None, steps

    # 2. crop to the bounding box of the ink
    crop = gray[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    steps["crop"] = crop

    # 3. scale so the longer side is 32 px (keep aspect ratio), then centre
    h, w = crop.shape
    scale = SIZE / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray((crop * 255).astype(np.uint8)).resize(
        (new_w, new_h), Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR)
    bitmap = np.zeros((SIZE, SIZE), dtype=np.float32)
    top, left = (SIZE - new_h) // 2, (SIZE - new_w) // 2
    bitmap[top: top + new_h, left: left + new_w] = np.asarray(small, dtype=np.float32) / 255.0
    steps["bitmap32"] = bitmap

    # 4. each 4x4 block -> ink count in 0..16 (mean of the block * 16)
    blocks = bitmap.reshape(SIZE // BLOCK, BLOCK, SIZE // BLOCK, BLOCK).mean(axis=(1, 3))
    counts = np.clip(np.rint(blocks * BLOCK * BLOCK), 0, 16)
    steps["counts8x8"] = counts

    # 5. same normalisation as the notebook: divide by 16
    features = (counts / 16.0).reshape(1, 64)
    return features, steps


def canvas_to_features(image_data: np.ndarray):
    return gray_to_features(canvas_to_gray(image_data))
