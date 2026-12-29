
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image

# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE = Path(__file__).parent

ORIGINAL_DIR = (
    BASE / "backend" / "model" /
    "orthopedic_mobilenetv2_final.keras"
)

REPACKED_PATH = (
    BASE / "backend" / "model" /
    "orthopedic_mobilenetv2_final_repacked.keras"
)

IMAGE_PATH = BASE / "uploads" / "hospital_test.jpeg"

CLASS_NAMES = ["Abnormal", "Normal"]


# --------------------------------
# 2. CHECK FILES
# --------------------------------

print("\n========== FILE CHECK ==========")

for path in [
    ORIGINAL_DIR / "config.json",
    ORIGINAL_DIR / "model.weights.h5",
    REPACKED_PATH,
    IMAGE_PATH
]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    print("Found:", path)


# --------------------------------
# 3. LOAD ORIGINAL MODEL
# --------------------------------

print("\nLoading original model...")

with open(ORIGINAL_DIR / "config.json", "r") as file:
    config = json.load(file)

original_model = tf.keras.models.model_from_json(
    json.dumps(config)
)

original_model.load_weights(
    ORIGINAL_DIR / "model.weights.h5"
)

print("Original model loaded successfully!")


# --------------------------------
# 4. LOAD REPACKED MODEL
# --------------------------------

print("\nLoading repacked model...")

repacked_model = tf.keras.models.load_model(
    REPACKED_PATH,
    compile=False
)

print("Repacked model loaded successfully!")


# --------------------------------
# 5. LOAD HOSPITAL X-RAY
# --------------------------------

print("\nLoading hospital X-ray...")

image = Image.open(IMAGE_PATH).convert("RGB")

print("Original image size:", image.size)

image = image.resize((224, 224))

image_array = np.asarray(
    image,
    dtype=np.float32
)

image_array = np.expand_dims(
    image_array,
    axis=0
)

print("Processed image shape:", image_array.shape)


# --------------------------------
# 6. PREDICTION COMPARISON
# --------------------------------

def test_prediction(model, model_name):

    probabilities = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    print(f"\n========== {model_name} ==========")

    for index, probability in enumerate(probabilities):
        print(
            f"{CLASS_NAMES[index]}: "
            f"{probability * 100:.2f}%"
        )

    print(
        "Predicted class:",
        CLASS_NAMES[predicted_index]
    )

    return probabilities


original_result = test_prediction(
    original_model,
    "ORIGINAL MODEL"
)

repacked_result = test_prediction(
    repacked_model,
    "REPACKED MODEL"
)


# --------------------------------
# 7. COMPARE RESULTS
# --------------------------------

print("\n========== FINAL COMPARISON ==========")

print(
    "Probabilities match:",
    np.allclose(
        original_result,
        repacked_result,
        rtol=1e-5,
        atol=1e-6
    )
)

print("\nHospital X-ray test completed.")
