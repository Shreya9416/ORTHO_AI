
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODEL_PATH = Path("backend/model/model.keras")
TEST_DIR = Path("dataset/test")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# --------------------------------------------------
# TEST BOTH POSSIBLE CLASS MAPPINGS
# --------------------------------------------------

mappings = {
    "Mapping A": ["Normal", "Abnormal"],
    "Mapping B": ["Abnormal", "Normal"]
}

y_true = []
y_pred_indices = []

# --------------------------------------------------
# PREDICT TEST IMAGES
# --------------------------------------------------

for actual_class in ["Normal", "Abnormal"]:

    folder = TEST_DIR / actual_class

    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    image_files = [
        p for p in folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    print(f"{actual_class} images: {len(image_files)}")

    for path in image_files:

        image = Image.open(path).convert("RGB")
        image = image.resize((224, 224))

        array = np.asarray(image, dtype=np.float32)
        array = np.expand_dims(array, axis=0)

        probabilities = model.predict(array, verbose=0)[0]

        if len(probabilities) != 2:
            raise ValueError("Expected exactly two model outputs.")

        predicted_index = int(np.argmax(probabilities))

        y_true.append(actual_class)
        y_pred_indices.append(predicted_index)

if not y_true:
    raise ValueError("No test images found.")

# --------------------------------------------------
# EVALUATE BOTH MAPPINGS
# --------------------------------------------------

print("\n===================================")
print("       CLASS MAPPING RESULTS")
print("===================================")

for mapping_name, class_names in mappings.items():

    y_pred = [
        class_names[index]
        for index in y_pred_indices
    ]

    accuracy = accuracy_score(y_true, y_pred) * 100

    print(f"\n{mapping_name}")
    print("Index 0:", class_names[0])
    print("Index 1:", class_names[1])
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=["Normal", "Abnormal"]
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=["Normal", "Abnormal"],
        zero_division=0
    ))

print("\n===================================")
print("       TESTING COMPLETED")
print("===================================")
