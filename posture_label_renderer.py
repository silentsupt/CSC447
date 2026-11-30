import os
from functools import lru_cache
from numbers import Integral
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
BACKGROUND_BGR = (24, 24, 24)
LABEL_PADDING = 5
def _find_thai_font():
    windows_directory = os.environ.get("WINDIR")
    if not windows_directory:
        raise FileNotFoundError("WINDIR is unset; install Tahoma or Leelaw UI Windows Thai fonts.")
    fonts_directory = Path(windows_directory) / "Fonts"
    for font_name in ("tahoma.ttf", "LeelawUI.ttf"):
        font_path = fonts_directory / font_name
        if font_path.is_file():
            return font_path
    raise FileNotFoundError(
        f"Thai label font not found; expected Tahoma (tahoma.ttf) or LeelawUI.ttf in {fonts_directory}.")
@lru_cache(maxsize=32)
def _font_for_size(font_size):
    font_path = _find_thai_font()
    try:
        return ImageFont.truetype(str(font_path), font_size)
    except OSError as error:
        raise RuntimeError(f"Could not load Thai label font: {font_path}") from error
def draw_posture_label(frame, text, origin, *, font_size=26, color=(0, 255, 0)):
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8):
        raise ValueError("frame must be a nonempty HxWx3 uint8 BGR image.")
    frame_height, frame_width = frame.shape[:2]
    if not frame_height or not frame_width:
        raise ValueError("frame must be a nonempty HxWx3 uint8 BGR image.")
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a nonempty string.")
    if not isinstance(origin, (tuple, list, np.ndarray)) or len(origin) != 2 or any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in origin):
        raise ValueError("origin must contain two integer coordinates.")
    requested_x, requested_y = (int(value) for value in origin)
    if (
        isinstance(font_size, bool)
        or not isinstance(font_size, Integral)
        or font_size <= 0):
        raise ValueError("font_size must be a positive integer.")
    current_font_size = int(font_size)
    if not isinstance(color, (tuple, list)) or len(color) != 3 or any(
        isinstance(channel, bool) or not isinstance(channel, Integral) or not 0 <= channel <= 255
        for channel in color):
        raise ValueError("color must be three BGR integer channels from 0 to 255.")
    pillow_image = Image.fromarray(frame[:, :, ::-1].copy(), mode="RGB")
    image_draw = ImageDraw.Draw(pillow_image)
    font = _font_for_size(current_font_size)
    text_bounds = image_draw.textbbox((0, 0), text, font=font)
    while (
        text_bounds[2] - text_bounds[0] + LABEL_PADDING * 2 > frame_width
        or text_bounds[3] - text_bounds[1] + LABEL_PADDING * 2 > frame_height
    ) and current_font_size > 6:
        current_font_size = max(6, current_font_size - 2)
        font = _font_for_size(current_font_size)
        text_bounds = image_draw.textbbox((0, 0), text, font=font)
    label_width = min(frame_width, text_bounds[2] - text_bounds[0] + LABEL_PADDING * 2)
    label_height = min(frame_height, text_bounds[3] - text_bounds[1] + LABEL_PADDING * 2)
    label_left = min(max(0, requested_x), frame_width - label_width)
    label_top = min(max(0, requested_y), frame_height - label_height)
    image_draw.rectangle(
        (
            label_left,
            label_top,
            label_left + label_width - 1,
            label_top + label_height - 1,
        ),fill=BACKGROUND_BGR[::-1],)
    text_origin_x = label_left + LABEL_PADDING - text_bounds[0]
    text_origin_y = label_top + LABEL_PADDING - text_bounds[1]
    image_draw.text(
        (text_origin_x, text_origin_y),
        text,
        font=font,
        fill=tuple(reversed(color)),)
    return np.asarray(pillow_image)[:, :, ::-1].copy()