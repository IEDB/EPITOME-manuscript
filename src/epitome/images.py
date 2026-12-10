import base64
import io
import logging
import math
import os
from pathlib import Path
from typing import List

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Per-image budget, in Qwen visual tokens, applied in encode_image_for_vlm; one token is a 28 x 28 px block
# (a 14 px ViT patch with merge_size 2). The default is Qwen2.5-VL's own ceiling: its preprocessor_config
# declares max_pixels 12845056, i.e. 16384 tokens. Qwen's example code uses 1280 instead, which is not a model
# limit and caps images more than twelve times below what the model accepts; at IMAGE_RESOLUTION_SCALE 4.0 it
# would downsample a rendered page back to roughly 144 DPI before sending it. This budget binds on full-page
# images but not on most table and figure crops, which are smaller; those are limited by IMAGE_RESOLUTION_SCALE
# instead, so the two have to be set together. Larger images cost proportionally more prefill, and a server may
# refuse more tokens than its own processor allows.
MAX_VISUAL_TOKENS = int(os.environ.get('EPITOME_MAX_VISUAL_TOKENS', 16384))
MAX_PIXELS = MAX_VISUAL_TOKENS * 28 * 28
MAX_SIDE = 4096


def stitch_images(image_paths: List, output_path, direction: str = 'vertical', target_multiple: int = 112) -> str:
    """
    Stitch images into one (stacked vertically or side by side), padded with white to a multiple of
    `target_multiple` in each dimension. Returns the saved path.
    """
    images = [Image.open(path) for path in image_paths]
    widths, heights = zip(*(img.size for img in images))

    if direction == 'vertical':
        stitched = Image.new('RGB', (max(widths), sum(heights)))
        y_offset = 0
        for img in images:
            stitched.paste(img, (0, y_offset))
            y_offset += img.height
    else:
        stitched = Image.new('RGB', (sum(widths), max(heights)))
        x_offset = 0
        for img in images:
            stitched.paste(img, (x_offset, 0))
            x_offset += img.width

    w, h = stitched.size
    new_w = math.ceil(w / target_multiple) * target_multiple
    new_h = math.ceil(h / target_multiple) * target_multiple
    ImageOps.pad(stitched, (new_w, new_h), color=(255, 255, 255)).save(output_path)
    return str(output_path)


def pad_image_to_64(image_path: str) -> str:
    """
    Pad image with black to dimensions that are multiples of 64, saved alongside as *_aligned.png.
    Returns the original path if no padding is needed.
    """
    image = Image.open(image_path)
    w, h = image.size
    if (w % 64 == 0) and (h % 64 == 0):
        return image_path
    new_img = Image.new("RGB", (math.ceil(w / 64) * 64, math.ceil(h / 64) * 64), (0, 0, 0))
    new_img.paste(image, (0, 0))
    aligned_path = str(image_path).replace('.png', '_aligned.png')
    new_img.save(aligned_path)
    return aligned_path


def encode_image(image_path) -> str:
    """Base64 of the raw image file."""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def encode_image_for_vlm(image_path) -> str:
    """
    Base64 JPEG of the image, downscaled to fit the VLM's pixel limits (aligned to Qwen's 28-pixel grid)
    and flattened to RGB.
    """
    image_path = Path(image_path)

    with Image.open(image_path) as image:
        image.load()

        width, height = image.size
        scale = min(
            1.0,
            (MAX_PIXELS / (width * height)) ** 0.5,
            MAX_SIDE / width,
            MAX_SIDE / height,
        )

        if scale < 1.0:
            new_width = max(28, (int(width * scale) // 28) * 28)
            new_height = max(28, (int(height * scale) // 28) * 28)
            logger.info(f"Resizing {image_path.name}: {width}x{height} -> {new_width}x{new_height}")
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Transparency is unnecessary for this kind of figure.
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        elif image.mode != "RGB":
            image = image.convert("RGB")

        # JPEG is usually much smaller for API transport.
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90, optimize=True)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")
