
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image


# =====================================================
# 1. IMAGE PREPARATION
# =====================================================

def _prepare_image(image):

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))

    array = np.asarray(image)

    if array.ndim == 2:
        array = cv2.cvtColor(
            array, cv2.COLOR_GRAY2RGB
        )

    if array.ndim == 3 and array.shape[-1] == 4:
        array = cv2.cvtColor(
            array, cv2.COLOR_RGBA2RGB
        )

    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected an RGB image.")

    if array.dtype != np.uint8:

        array = np.nan_to_num(array)

        if array.max(initial=0) <= 1.0:
            array = array * 255.0

        array = np.clip(
            array, 0, 255
        ).astype(np.uint8)

    return array


# =====================================================
# 2. HEATMAP RESIZING
# =====================================================

def _resize_heatmap(heatmap, width, height):

    heatmap = np.asarray(
        heatmap, dtype=np.float32
    )

    heatmap = np.squeeze(heatmap)

    if heatmap.ndim != 2:
        raise ValueError("Expected a 2D heatmap.")

    heatmap = np.nan_to_num(heatmap)

    heatmap = cv2.resize(
        heatmap, (width, height)
    )

    minimum = float(heatmap.min())
    maximum = float(heatmap.max())

    if maximum > minimum:
        heatmap = (
            (heatmap - minimum) /
            (maximum - minimum)
        )
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap


# =====================================================
# 3. FIND LAST CONVOLUTIONAL LAYER
# =====================================================

def _find_last_conv_layer(model):

    nested_models = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    ]

    for nested_model in reversed(nested_models):

        conv_layers = [
            layer for layer in nested_model.layers
            if isinstance(layer, tf.keras.layers.Conv2D)
        ]

        if conv_layers:
            return nested_model, conv_layers[-1]

    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if conv_layers:
        return None, conv_layers[-1]

    raise ValueError(
        "No convolutional layer found in the model."
    )


# =====================================================
# 4. GENERATE GRAD-CAM
# =====================================================

def generate_gradcam(
    model,
    image_array,
    pred_index=None
):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    if image_tensor.shape.rank != 4:
        raise ValueError(
            "Input must have shape (1, 224, 224, 3)."
        )

    nested_model, last_conv_layer = (
        _find_last_conv_layer(model)
    )

    if nested_model is not None:

        feature_model = tf.keras.Model(
            inputs=nested_model.inputs,
            outputs=[
                last_conv_layer.output,
                nested_model.output
            ]
        )

        nested_index = list(model.layers).index(
            nested_model
        )

        previous_layers = model.layers[:nested_index]
        following_layers = model.layers[nested_index + 1:]

    else:

        feature_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[
                last_conv_layer.output,
                model.output
            ]
        )

        previous_layers = []
        following_layers = []

    with tf.GradientTape() as tape:

        x = image_tensor

        for layer in previous_layers:

            if isinstance(
                layer, tf.keras.layers.InputLayer
            ):
                continue

            x = layer(x)

        conv_outputs, predictions = feature_model(
            x, training=False
        )

        for layer in following_layers:

            if isinstance(
                layer, tf.keras.layers.InputLayer
            ):
                continue

            predictions = layer(predictions)

        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]

        if pred_index is None:
            pred_index = int(
                tf.argmax(predictions[0]).numpy()
            )

        class_score = predictions[:, int(pred_index)]

    gradients = tape.gradient(
        class_score, conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Could not calculate Grad-CAM gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.nn.relu(heatmap)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return heatmap.numpy()


# =====================================================
# 5. THREE-COLOUR ACTIVATION MAP
# =====================================================


# ==========================================
# SMOOTH THREE-COLOUR GRAD-CAM
# ==========================================

def create_three_color_map(normalized_heatmap):

    heatmap = np.asarray(
        normalized_heatmap,
        dtype=np.float32
    )

    heatmap = np.nan_to_num(heatmap)
    heatmap = np.clip(heatmap, 0.0, 1.0)

    # Smooth the activation map
    heatmap = cv2.GaussianBlur(
        heatmap,
        (0, 0),
        sigmaX=5,
        sigmaY=5
    )

    # Three main colours: Green, Yellow, Red
    green = np.array([50, 190, 90], dtype=np.float32)
    yellow = np.array([255, 210, 50], dtype=np.float32)
    red = np.array([240, 55, 55], dtype=np.float32)

    colored = np.zeros(
        (*heatmap.shape, 3),
        dtype=np.float32
    )

    # Smooth Green -> Yellow
    first = np.clip(heatmap / 0.5, 0, 1)
    first = first * first * (3 - 2 * first)

    # Smooth Yellow -> Red
    second = np.clip((heatmap - 0.5) / 0.5, 0, 1)
    second = second * second * (3 - 2 * second)

    lower = (
        green[None, None, :] * (1 - first[..., None]) +
        yellow[None, None, :] * first[..., None]
    )

    upper = (
        yellow[None, None, :] * (1 - second[..., None]) +
        red[None, None, :] * second[..., None]
    )

    colored = np.where(
        (heatmap <= 0.5)[..., None],
        lower,
        upper
    )

    return np.clip(colored, 0, 255).astype(np.uint8)


# ==========================================
# SMOOTH GRAD-CAM OVERLAY
# ==========================================

def create_gradcam_overlay(
    image,
    heatmap,
    alpha=0.30
):

    image_array = _prepare_image(image)

    height, width = image_array.shape[:2]

    normalized = _resize_heatmap(
        heatmap, width, height
    )

    # Smooth the heatmap before colouring
    normalized = cv2.GaussianBlur(
        normalized,
        (0, 0),
        sigmaX=4,
        sigmaY=4
    )

    maximum = normalized.max()

    if maximum > 0:
        normalized = normalized / maximum

    colored = create_three_color_map(normalized)

    # Smoothly fade in the heatmap instead of using a hard mask
    opacity = np.clip(
        (normalized - 0.10) / 0.35,
        0,
        1
    )

    opacity = opacity * opacity * (3 - 2 * opacity)
    opacity = opacity[..., None] * alpha

    overlay = (
        image_array.astype(np.float32) * (1 - opacity) +
        colored.astype(np.float32) * opacity
    )

    return np.clip(
        overlay, 0, 255
    ).astype(np.uint8)



# =====================================================
# 7. HIGHLIGHTED OVERLAY
# =====================================================

def create_highlighted_overlay(
    image,
    heatmap,
    threshold_percentile=85,
    alpha=0.45,
    min_contour_area=20
):

    image_array = _prepare_image(image)

    height, width = image_array.shape[:2]

    normalized = _resize_heatmap(
        heatmap, width, height
    )

    overlay = create_gradcam_overlay(
        image_array,
        normalized,
        alpha
    )

    threshold = np.percentile(
        normalized,
        threshold_percentile
    )

    mask = (
        normalized >= threshold
    ).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= min_contour_area
    ]

    cv2.drawContours(
        overlay,
        valid_contours,
        -1,
        (255, 48, 48),
        2
    )

    return overlay


# =====================================================
# 8. LOCALIZE ATTENTION REGIONS
# =====================================================

def localize_attention_regions(
    image,
    heatmap,
    threshold_percentile=85,
    min_area=20
):

    image_array = _prepare_image(image)

    height, width = image_array.shape[:2]

    normalized = _resize_heatmap(
        heatmap, width, height
    )

    threshold = np.percentile(
        normalized,
        threshold_percentile
    )

    mask = (
        normalized >= threshold
    ).astype(np.uint8) * 255

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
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
            (255, 48, 48),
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


# =====================================================
# 9. SAVE GRAD-CAM IMAGE
# =====================================================

def save_gradcam_image(
    overlay,
    output_path="outputs/gradcam_result.jpg"
):

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image_array = _prepare_image(overlay)

    Image.fromarray(
        image_array
    ).save(output)

    return str(output)
