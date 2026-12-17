# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1-Flash multimodal sample preprocessing.

This module keeps the DeepSeek-specific tokenizer and sample processor out of
the generic TorchTitan data pipeline. It only produces sample dicts; packing,
collation and model integration are separate steps.
"""

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
import torchvision.transforms.v2.functional as TVF
from PIL import Image

from torchtitan.components.data.multimodal.mm_datasets import _tokenize_mm_text
from torchtitan.components.data.multimodal.utils.image import _decode_image
from torchtitan.components.tokenizer import MultiModalTokenizer


logger = logging.getLogger(__name__)


class DeepSeekMultiModalTokenizer(MultiModalTokenizer):
    """MultiModalTokenizer with an extra image_newline token for DeepSeek.

    DeepSeek's reference inference code uses one image token ID plus a parallel
    token-type tensor. This implementation instead uses distinct special token
    IDs: the inherited image/vision_start/vision_end tokens plus a new
    image_newline token. All of them must exist in the loaded tokenizer.

    The base class still requires video_token. DeepSeek-V4.1-Flash has no video
    path; if the tokenizer has no video token, pass image_token for video_token.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(MultiModalTokenizer.Config):
        image_newline_token: str

    TOKEN_FIELDS = (*MultiModalTokenizer.TOKEN_FIELDS, "image_newline")
    LOSS_MASK_TOKEN_FIELDS = (
        *MultiModalTokenizer.LOSS_MASK_TOKEN_FIELDS,
        "image_newline",
    )


def _num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """DeepSeek's image span token count, including row newlines and ends."""
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
) -> tuple[int, int]:
    """Return the LLM token grid after the aligner downsample."""
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def _solve_resize_ratio(
    height: int,
    width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
    """Largest aspect-preserving patch-aligned size within the token budget."""
    aspect = height / width
    max_w_tokens = math.sqrt((max_n_token - 2) / aspect + 0.25) - 0.5
    max_h_tokens = max_w_tokens * aspect
    cell = patch_size * downsample_ratio
    if max_w_tokens < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_tokens < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(
        math.floor(max_w_tokens) * cell / width,
        math.floor(max_h_tokens) * cell / height,
    )
    return (
        math.floor(height * beta / patch_size) * patch_size,
        math.floor(width * beta / patch_size) * patch_size,
    )


def _safe_resize(
    height: int,
    width: int,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
    """Apply the token budget to an already patch-aligned size."""
    n_llm_h, n_llm_w = _llm_grid(
        best_height, best_width, patch_size, downsample_ratio
    )
    if _num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = _solve_resize_ratio(
            height, width, patch_size, downsample_ratio, max_n_token
        )
        n_llm_h, n_llm_w = _llm_grid(
            best_height, best_width, patch_size, downsample_ratio
        )
        assert _num_image_tokens(n_llm_h, n_llm_w) <= max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def _plan_image_grid(
    height: int,
    width: int,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
) -> tuple[int, int, int, int]:
    """Plan the image size using DeepSeek's image-grid procedure.

    Returns ``(best_h, best_w, n_llm_h, n_llm_w)``. This follows
    ``plan_image_grid`` in DeepSeek-V4.1-Flash's
    ``inference/image_processor.py``; its optional ``vision_max_wh_ratio``
    branch is omitted because the released checkpoint config sets it to None.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image height and width must be positive")
    if min(patch_size, downsample_ratio, max_n_token, min_pixels) <= 0:
        raise ValueError("vision geometry settings must be positive")

    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
        width = int(width * scale)
        height = int(height * scale)

    best_width = math.ceil(width / patch_size) * patch_size
    best_height = math.ceil(height / patch_size) * patch_size
    n_llm_h, n_llm_w, best_height, best_width = _safe_resize(
        height,
        width,
        best_height,
        best_width,
        patch_size,
        downsample_ratio,
        max_n_token,
    )
    return best_height, best_width, n_llm_h, n_llm_w


def _resize_and_pad_deepseek(
    image_CHW: torch.Tensor,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """Resize keeping aspect ratio, then center-pad with gray (127)."""
    _, height, width = image_CHW.shape
    scale = min(target_h / height, target_w / width)
    resized_h = max(1, round(height * scale))
    resized_w = max(1, round(width * scale))
    if (resized_h, resized_w) != (height, width):
        image_CHW = TVF.resize(
            image_CHW,
            [resized_h, resized_w],
            interpolation=TVF.InterpolationMode.BICUBIC,
            antialias=True,
        )

    pad_h = target_h - resized_h
    pad_w = target_w - resized_w
    if pad_h or pad_w:
        left = round(pad_w * 0.5)
        top = round(pad_h * 0.5)
        image_CHW = TVF.pad(
            image_CHW,
            [left, top, pad_w - left, pad_h - top],
            fill=127,
        )
    return image_CHW


def _process_image_deepseek(
    image: str | bytes | Image.Image,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
) -> tuple[torch.Tensor, int, int] | None:
    """Return (pixels, n_llm_h, n_llm_w) for one image.

    ``pixels`` is ``(1, H, W, 3)`` float32. Patchification is left to the
    collator so this layer matches the existing sample-processor boundary.
    """
    try:
        image_CHW = _decode_image(image)
        height, width = image_CHW.shape[-2:]
        best_h, best_w, n_llm_h, n_llm_w = _plan_image_grid(
            height,
            width,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            max_n_token=max_n_token,
            min_pixels=min_pixels,
        )
        image_CHW = _resize_and_pad_deepseek(image_CHW, best_h, best_w)
        image_CHW = TVF.to_dtype(image_CHW, torch.float32, scale=True)
        image_CHW = TVF.normalize(
            image_CHW,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            inplace=True,
        )
        pixels = image_CHW.permute(1, 2, 0).unsqueeze(0)
        return pixels, n_llm_h, n_llm_w
    except Exception as e:
        logger.warning(f"Error processing image: {e}")
        return None


def _insert_vision_placeholders_deepseek(
    input_parts: list[str | None],
    image_grids: list[tuple[int, int]],
    *,
    image_start_token: str,
    image_token: str,
    image_newline_token: str,
    image_end_token: str,
    eos_token: str = "",
) -> str:
    """Expand each None into DeepSeek's row-aware image token layout."""
    output_parts: list[str] = []
    image_idx = 0
    for part in input_parts:
        if part is not None:
            output_parts.append(part)
            continue
        if image_idx >= len(image_grids):
            raise ValueError("more vision placeholders than processed images")
        n_llm_h, n_llm_w = image_grids[image_idx]
        image_idx += 1
        row = [*([image_token] * n_llm_w), image_newline_token]
        output_parts.extend(
            [
                image_start_token,
                *([*row] * n_llm_h),
                image_end_token,
            ]
        )

    if image_idx != len(image_grids):
        raise ValueError("more processed images than vision placeholders")
    result = "".join(output_parts).strip()
    if eos_token and not result.endswith(eos_token):
        result += eos_token
    return result


def _process_mm_sample_deepseek(
    texts: list[str | None],
    images: list[str | bytes | Image.Image | None],
    tokenizer: DeepSeekMultiModalTokenizer,
    *,
    patch_size: int = 14,
    downsample_ratio: int = 3,
    max_n_token: int = 1024,
    min_pixels: int = 544 * 544,
) -> dict[str, Any] | None:
    """Produce one DeepSeek-V4.1-Flash multimodal sample.

    A ``None`` in ``texts`` marks the position of the corresponding image in
    ``images``. The returned dict contains ``input_ids``, ``labels``,
    ``positions`` and one ``(1, H, W, 3)`` float32 tensor per image in
    ``pixel_values``.
    """
    if not texts or len(texts) != len(images):
        return None
    if any(text is None and image is None for text, image in zip(texts, images)):
        return None

    processed_images: list[torch.Tensor] = []
    image_grids: list[tuple[int, int]] = []
    for idx, image in enumerate(images):
        if image is None:
            continue
        processed = _process_image_deepseek(
            image,
            patch_size=patch_size,
            downsample_ratio=downsample_ratio,
            max_n_token=max_n_token,
            min_pixels=min_pixels,
        )
        if processed is None:
            logger.warning("Cannot process all images for sample. Dropping")
            return None
        pixels, n_llm_h, n_llm_w = processed
        processed_images.append(pixels)
        image_grids.append((n_llm_h, n_llm_w))
        texts[idx] = None

    processed_text = _insert_vision_placeholders_deepseek(
        texts,
        image_grids,
        image_start_token=tokenizer.vision_start_token,
        image_token=tokenizer.image_token,
        image_newline_token=tokenizer.image_newline_token,
        image_end_token=tokenizer.vision_end_token,
        eos_token=tokenizer.eos_token,
    )
    text_fields = _tokenize_mm_text(processed_text, tokenizer)
    if text_fields is None:
        return None
    return {**text_fields, "pixel_values": processed_images}
