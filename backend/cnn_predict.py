
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

# =============================================
# 1. PROJECT PATHS
# =============================================

BACKEND_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BACKEND_DIR
    / "model"
    / "orthopedic_mobilenetv2_final.keras"
)

CLASS_PATH = (
    BACKEND_DIR
    / "model"
    / "class_names.json"
)

IMAGE_SIZE = (224, 224)

EXPECTED_CLASSES = {
    "0": "Abnormal",
    "1": "Normal"
}

# =============================================
# 2. LOAD CLASS NAMES
# =============================================

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_PATH}"
    )

with open(CLASS_PATH, "r") as file:
    CLASS_NAMES = json.load(file)

if CLASS_NAMES != EXPECTED_CLASSES:
    raise ValueError(
        f"Incorrect class mapping: {CLASS_NAMES}. "
        f"Expected: {EXPECTED_CLASSES}"
    )

# =============================================
# 3. LOAD TRAINED MOBILENETV2 MODEL
# =============================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

print("\n========================================")
print("       ORTHO-AI CNN MODEL LOADING")
print("========================================")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# =============================================
# 4. VERIFY MODEL ARCHITECTURE
# =============================================

print("\n========== MODEL VERIFICATION ==========")

print("Model path:", MODEL_PATH)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Class mapping:", CLASS_NAMES)

if model.input_shape != (None, 224, 224, 3):
    raise ValueError(
        f"Unexpected model input shape: {model.input_shape}"
    )

if model.output_shape[-1] != 2:
    raise ValueError(
        "Expected two output classes (Softmax)."
    )

# Check model's internal preprocessing layers.
print("\n========== PREPROCESSING LAYERS ==========")

for layer in model.layers:
    if (
        "rescal" in layer.name.lower()
        or "normal" in layer.name.lower()
        or "mobilenet" in layer.name.lower()
    ):
        print(
            layer.name,
            "->",
            layer.__class__.__name__
        )

    if isinstance(layer, tf.keras.Model):
        for sublayer in layer.layers:
            if (
                "rescal" in sublayer.name.lower()
                or "normal" in sublayer.name.lower()
            ):
                print(
                    "  ",
                    sublayer.name,
                    "->",
                    sublayer.__class__.__name__
                )

print("\nMobileNetV2 loaded successfully!")
print("========================================\n")

# =============================================
# 5. IMAGE PREPROCESSING
# =============================================

def preprocess_xray(image_path):

    """
    Load and prepare an X-ray image.

    Processing:
    1. Read original image.
    2. Correct image orientation.
    3. Convert to RGB.
    4. Resize to 224 x 224.
    5. Convert to float32.
    6. Add batch dimension.

    No external normalization is applied here.
    This preserves the existing model's assumed
    internal preprocessing pipeline.

    IMPORTANT:
    This is correct only if the model's internal
    preprocessing matches the training pipeline.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"X-ray image not found: {image_path}"
        )

    try:

        with Image.open(image_path) as original:

            image = ImageOps.exif_transpose(
                original
            ).convert("RGB")

    except Exception as error:

        raise ValueError(
            f"Unable to read X-ray image: {error}"
        ) from error

    original_size = image.size

    # Convert to NumPy
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # TensorFlow resizing
    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    image_tensor = tf.image.resize(
        image_tensor,
        IMAGE_SIZE,
        method="bilinear"
    )

    # Add batch dimension
    image_tensor = tf.expand_dims(
        image_tensor,
        axis=0
    )

    image_tensor = tf.cast(
        image_tensor,
        tf.float32
    )

    # Validate input
    if image_tensor.shape != (1, 224, 224, 3):
        raise ValueError(
            f"Unexpected image shape: {image_tensor.shape}"
        )

    if not bool(
        tf.reduce_all(
            tf.math.is_finite(image_tensor)
        ).numpy()
    ):
        raise ValueError(
            "Image contains invalid pixel values."
        )

    return image_tensor, original_size


# =============================================
# 6. PREDICT X-RAY IMAGE
# =============================================

def predict_xray(image_path):

    """
    Predict whether an X-ray is Normal or Abnormal.

    Returns:
        predicted_class
        predicted_index
        confidence
        probabilities
    """

    # Prepare image
    image_tensor, original_size = preprocess_xray(
        image_path
    )

    # Model prediction
    probabilities = model.predict(
        image_tensor,
        verbose=0
    )[0]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float32
    )

    # Validate output
    if probabilities.shape != (2,):
        raise ValueError(
            f"Unexpected model output: {probabilities.shape}"
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "Model returned invalid probabilities."
        )

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError(
            "Model returned values outside probability range."
        )

    if not np.isclose(
        np.sum(probabilities),
        1.0,
        atol=1e-3
    ):
        raise ValueError(
            "Model output is not a valid Softmax distribution."
        )

    # Get predicted class
    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[
        str(predicted_index)
    ]

    confidence = float(
        probabilities[predicted_index]
    )

    # Individual class probabilities
    abnormal_probability = float(
        probabilities[0]
    )

    normal_probability = float(
        probabilities[1]
    )

    # =========================================
    # 7. DEBUG INFORMATION
    # =========================================

    print("\n========================================")
    print("          ORTHO-AI CNN PREDICTION")
    print("========================================")

    print("Image:", Path(image_path).name)

    print("Original image size:", original_size)

    print("Processed image size:", IMAGE_SIZE)

    print("Input pixel range:",
          float(tf.reduce_min(image_tensor)),
          "to",
          float(tf.reduce_max(image_tensor)))

    print("\nCLASS PROBABILITIES")

    print(
        f"Abnormal: {abnormal_probability * 100:.2f}%"
    )

    print(
        f"Normal:   {normal_probability * 100:.2f}%"
    )

    print("\nFINAL PREDICTION")

    print("Predicted index:", predicted_index)

    print("Predicted class:", predicted_class)

    print(
        f"Confidence: {confidence * 100:.2f}%"
    )

    print("========================================\n")

    # =========================================
    # 8. RETURN RESULTS
    # =========================================

    return {
        "predicted_class": predicted_class,

        "predicted_index": predicted_index,

        "confidence": confidence,

        "probabilities": {
            "Abnormal": abnormal_probability,
            "Normal": normal_probability
        }
    }


# =============================================
# 9. STANDALONE TEST
# =============================================

if __name__ == "__main__":

    print("Testing ORTHO-AI CNN prediction pipeline")

    test_image = (
        BACKEND_DIR.parent
        / "dataset"
        / "test"
        / "Normal"
        / "Normal_0.jpg"
    )

    if test_image.exists():

        result = predict_xray(test_image)

        print("\nTEST RESULT")
        print("-----------------------------")
        print("Class:", result["predicted_class"])
        print(
            "Confidence:",
            f"{result['confidence'] * 100:.2f}%"
        )
        print("Probabilities:", result["probabilities"])

    else:

        print("Test image not found:", test_image)
