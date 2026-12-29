
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


# --------------------------------------------------
# 1. MODEL PATHS
# --------------------------------------------------

original_dir = Path(
    "backend/model/orthopedic_mobilenetv2_final.keras"
)

original_config_path = original_dir / "config.json"
original_weights_path = original_dir / "model.weights.h5"

current_model_path = Path(
    "backend/model/orthopedic_mobilenetv2_final_repacked.keras"
)


# --------------------------------------------------
# 2. CHECK FILES
# --------------------------------------------------

print("\n========== FILE CHECK ==========")

for path in [
    original_config_path,
    original_weights_path,
    current_model_path
]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    print(f"Found: {path}")


# --------------------------------------------------
# 3. LOAD CURRENT REPACKED MODEL
# --------------------------------------------------

print("\n========== LOADING CURRENT MODEL ==========")

current_model = tf.keras.models.load_model(
    current_model_path,
    compile=False
)

print("Current model loaded successfully!")


# --------------------------------------------------
# 4. RECONSTRUCT ORIGINAL MODEL
# --------------------------------------------------

print("\n========== LOADING ORIGINAL MODEL ==========")

with open(original_config_path, "r") as file:
    original_config = json.load(file)

original_model = tf.keras.models.model_from_json(
    json.dumps(original_config)
)

original_model.load_weights(original_weights_path)

print("Original model loaded successfully!")


# --------------------------------------------------
# 5. COMPARE MODEL ARCHITECTURE
# --------------------------------------------------

print("\n========== MODEL DETAILS ==========")

print("Original input shape:", original_model.input_shape)
print("Current input shape:", current_model.input_shape)

print("Original output shape:", original_model.output_shape)
print("Current output shape:", current_model.output_shape)

print("Original parameters:", original_model.count_params())
print("Current parameters:", current_model.count_params())

architecture_matches = (
    original_model.input_shape == current_model.input_shape
    and original_model.output_shape == current_model.output_shape
    and original_model.count_params() == current_model.count_params()
)

print(
    "Architecture comparison:",
    "MATCH" if architecture_matches else "DIFFERENT"
)


# --------------------------------------------------
# 6. COMPARE TRAINED WEIGHTS
# --------------------------------------------------

print("\n========== WEIGHT COMPARISON ==========")

original_weights = original_model.get_weights()
current_weights = current_model.get_weights()

print("Original weight arrays:", len(original_weights))
print("Current weight arrays:", len(current_weights))

if len(original_weights) != len(current_weights):

    print("RESULT: Different numbers of weight arrays.")
    weights_match = False

else:

    weights_match = True
    max_difference = 0.0

    for index, (original, current) in enumerate(
        zip(original_weights, current_weights)
    ):

        if original.shape != current.shape:
            print(f"Shape mismatch at array {index}")
            weights_match = False
            continue

        if original.size > 0:
            difference = float(
                np.max(np.abs(original - current))
            )

            max_difference = max(
                max_difference,
                difference
            )

        if not np.allclose(
            original,
            current,
            rtol=1e-5,
            atol=1e-6
        ):
            weights_match = False

    print("Maximum weight difference:", max_difference)

if weights_match:
    print("RESULT: ORIGINAL AND REPACKED WEIGHTS MATCH.")
else:
    print("RESULT: ORIGINAL AND REPACKED WEIGHTS DO NOT MATCH.")


# --------------------------------------------------
# 7. COMPARE PREDICTIONS ON A TEST IMAGE
# --------------------------------------------------

print("\n========== PREDICTION COMPARISON ==========")

test_image_path = Path("dataset/test/Normal/Normal_0.jpg")

if test_image_path.exists():

    from PIL import Image

    image = Image.open(test_image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    original_prediction = original_model.predict(
        image_array,
        verbose=0
    )[0]

    current_prediction = current_model.predict(
        image_array,
        verbose=0
    )[0]

    print("Original model probabilities:", original_prediction)
    print("Current model probabilities:", current_prediction)

    print(
        "Prediction arrays match:",
        np.allclose(
            original_prediction,
            current_prediction,
            rtol=1e-5,
            atol=1e-6
        )
    )

else:
    print("Test image not found. Prediction comparison skipped.")


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")

print("Architecture matches:", architecture_matches)
print("Trained weights match:", weights_match)

if architecture_matches and weights_match:
    print("Both models have matching architecture and weights.")
else:
    print("The models have differences that need investigation.")

print("\nInspection completed successfully.")
