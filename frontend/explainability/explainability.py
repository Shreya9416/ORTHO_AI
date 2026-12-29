import os

import cv2
import numpy as np
from PIL import Image


def _prepare_image(image):
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim == 2:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.shape[-1] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    return array.astype(np.uint8)


def _resize_heatmap(heatmap, width, height):
    heatmap = np.asarray(heatmap, dtype=np.float32)
    heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=0.0, neginf=0.0)
    heatmap = cv2.resize(heatmap, (width, height))
    minimum, maximum = float(heatmap.min()), float(heatmap.max())
    if maximum > minimum:
        heatmap = (heatmap - minimum) / (maximum - minimum)
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)
    return heatmap


def create_gradcam_overlay(image, heatmap, alpha=0.40):
    """Create the standard Grad-CAM colour overlay."""
    image_array = _prepare_image(image)
    h, w = image_array.shape[:2]
    normalized = _resize_heatmap(heatmap, w, h)
    colored = cv2.applyColorMap(
        np.uint8(255 * normalized),
        cv2.COLORMAP_JET
    )
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(
        image_array, 1.0 - alpha, colored, alpha, 0
    )


def create_highlighted_overlay(
    image,
    heatmap,
    threshold_percentile=85,
    alpha=0.22,
    min_contour_area=20
):
    """
    Draw a red outline around the strongest Grad-CAM activation region.

    This is a visualization of model attention, not a medically validated
    lesion segmentation or vertebra detector.
    """
    image_array = _prepare_image(image)
    h, w = image_array.shape[:2]
    normalized = _resize_heatmap(heatmap, w, h)

    threshold = float(np.percentile(normalized, threshold_percentile))
    mask = (normalized >= threshold).astype(np.uint8) * 255

    # Clean isolated pixels while preserving connected high-activation areas.
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Preserve the familiar Grad-CAM colour overlay and add a red
    # contour around its strongest activation region.
    colored = cv2.applyColorMap(
        np.uint8(255 * normalized),
        cv2.COLORMAP_JET
    )
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    tinted = cv2.addWeighted(image_array, 1.0 - alpha, colored, alpha, 0)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    valid_contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= min_contour_area
    ]
    cv2.drawContours(tinted, valid_contours, -1, (255, 0, 0), 2)
    return tinted


def save_gradcam_image(overlay, output_path="outputs/gradcam_result.jpg"):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(overlay).astype(np.uint8)).save(output)
    return str(output)


from pathlib import Path

import cv2
import numpy as np


def localize_attention_regions(
    image,
    heatmap,
    threshold_percentile=85,
    min_area=20
):
    """
    Identify high-activation regions and draw bounding boxes.
    Returns: overlay, mask, bounding_boxes
    """

    if hasattr(image, "convert"):
        image_array = np.asarray(
            image.convert("RGB")
        )
    else:
        image_array = np.asarray(image)

    height, width = image_array.shape[:2]

    heatmap = np.asarray(
        heatmap, dtype=np.float32
    )

    heatmap = np.nan_to_num(heatmap)

    heatmap = cv2.resize(
        heatmap, (width, height)
    )

    minimum = heatmap.min()
    maximum = heatmap.max()

    if maximum > minimum:
        heatmap = (
            (heatmap - minimum) /
            (maximum - minimum)
        )

    threshold = np.percentile(
        heatmap, threshold_percentile
    )

    mask = (
        heatmap >= threshold
    ).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    overlay = image_array.copy()
    bounding_boxes = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            overlay,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        bounding_boxes.append({
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "area": int(area)
        })

    return overlay, mask, bounding_boxes

