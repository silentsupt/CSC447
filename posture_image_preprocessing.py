import math
import numpy as np
PADDING_COLOR_BGR = (114, 114, 114)
DEFAULT_PADDING_RATIO = 0.08
def prepare_person_square(frame, box_xyxy, padding_ratio=DEFAULT_PADDING_RATIO):
    """Crop a padded person box and center it on a gray square canvas."""
    frame_bgr = np.asarray(frame) if frame is not None else None
    if (frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0 or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8):
        raise ValueError("frame must be a nonempty HxWx3 uint8 BGR image")
    if isinstance(padding_ratio, (bool, np.bool_)):
        raise ValueError("padding_ratio must be a finite nonnegative number")
    try:
        padding_fraction = float(padding_ratio)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("padding_ratio must be a finite nonnegative number") from error
    if not math.isfinite(padding_fraction) or padding_fraction < 0:
        raise ValueError("padding_ratio must be a finite nonnegative number")
    try:
        box_coordinates = np.asarray(box_xyxy, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("box_xyxy must contain four finite pixel coordinates") from error
    if box_coordinates.shape != (4,) or not np.isfinite(box_coordinates).all():
        raise ValueError("box_xyxy must contain four finite pixel coordinates")
    box_left, box_top, box_right, box_bottom = (
        float(value) for value in box_coordinates
    )
    if box_right <= box_left or box_bottom <= box_top:
        raise ValueError("box_xyxy must have positive width and height")
    frame_height, frame_width = frame_bgr.shape[:2]
    visible_left = max(0.0, box_left)
    visible_top = max(0.0, box_top)
    visible_right = min(float(frame_width), box_right)
    visible_bottom = min(float(frame_height), box_bottom)
    if visible_right <= visible_left or visible_bottom <= visible_top:
        raise ValueError("box_xyxy must intersect the frame")
    horizontal_padding = (box_right - box_left) * padding_fraction
    vertical_padding = (box_bottom - box_top) * padding_fraction
    crop_left = max(0, math.floor(box_left - horizontal_padding))
    crop_top = max(0, math.floor(box_top - vertical_padding))
    crop_right = min(frame_width, math.ceil(box_right + horizontal_padding))
    crop_bottom = min(frame_height, math.ceil(box_bottom + vertical_padding))
    person_crop = frame_bgr[crop_top:crop_bottom, crop_left:crop_right]
    crop_height, crop_width = person_crop.shape[:2]
    square_side = max(crop_height, crop_width)
    padded_square = np.full(
        (square_side, square_side, 3), PADDING_COLOR_BGR, dtype=np.uint8
    )
    horizontal_offset = (square_side - crop_width) // 2
    vertical_offset = (square_side - crop_height) // 2
    padded_square[
        vertical_offset:vertical_offset + crop_height,
        horizontal_offset:horizontal_offset + crop_width,
    ] = person_crop
    return padded_square
