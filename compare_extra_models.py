
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset" / "test"
MODEL_DIR = BASE_DIR / "model_comparision"

MODEL_FOLDERS = {
    "DenseNet121 Augmented":
        MODEL_DIR / "orthopedic_densenet121_augmented_final (2).keras (1)",

    "DenseNet121 Original":
        MODEL_DIR / "orthopedic_densenet121_original_final.keras (1)",

    "EfficientNetB0":
        MODEL_DIR / "orthopedic_efficientnetb0_final.keras (1)",

    "MobileNetV2":
        MODEL_DIR / "orthopedic_mobilenetv2_final.keras (1)"
}

LABELS = ["Abnormal", "Normal"]


# ==========================================
# 2. LOAD EXTRACTED MODEL
# ==========================================

def load_extracted_model(folder):

    config_path = folder / "config.json"
    weights_path = folder / "model.weights.h5"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    if not weights_path.exists():
        raise FileNotFoundError(weights_path)

    with open(config_path, "r") as f:
        config = json.load(f)

    model = tf.keras.models.model_from_json(
        json.dumps(config)
    )

    model.load_weights(weights_path)

    return model


# ==========================================
# 3. LOAD TEST DATASET
# ==========================================

def load_test_data():

    images = []
    labels = []

    for label in LABELS:

        folder = TEST_DIR / label

        if not folder.exists():
            raise FileNotFoundError(folder)

        for file in sorted(folder.iterdir()):

            if file.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]:
                continue

            image = Image.open(file).convert("RGB")
            image = image.resize((224, 224))

            images.append(
                np.asarray(image, dtype=np.float32)
            )

            labels.append(label)

    return np.array(images), np.array(labels)


# ==========================================
# 4. MODEL PREPROCESSING
# ==========================================

def preprocess_images(name, images):

    x = images.copy()

    if name == "DenseNet121 Augmented":
        x = tf.keras.applications.densenet.preprocess_input(x)

    elif name == "DenseNet121 Original":
        x = tf.keras.applications.densenet.preprocess_input(x)

    elif name == "MobileNetV2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    elif name == "EfficientNetB0":
        # Assumes the model contains its own
        # rescaling / normalization layers.
        x = x

    return x


# ==========================================
# 5. EVALUATE MODEL
# ==========================================

def evaluate_model(name, folder, images, actual_labels):

    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("=" * 60)

    print("Loading model...")

    model = load_extracted_model(folder)

    print("Model loaded successfully!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    x = preprocess_images(name, images)

    scores = model.predict(
        x,
        batch_size=8,
        verbose=0
    )

    if scores.ndim != 2 or scores.shape[1] != 1:
        raise ValueError(
            f"Expected sigmoid output (N,1), got {scores.shape}"
        )

    scores = scores.reshape(-1)

    results = {}

    for positive_class in ["Abnormal", "Normal"]:

        negative_class = (
            "Normal" if positive_class == "Abnormal"
            else "Abnormal"
        )

        predicted = np.where(
            scores >= 0.5,
            positive_class,
            negative_class
        )

        accuracy = accuracy_score(
            actual_labels, predicted
        )

        precision = precision_score(
            actual_labels,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            actual_labels,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            actual_labels,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        results[positive_class] = {
            "accuracy": accuracy * 100,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100
        }

        print(
            f"\nMapping: output >= 0.5 means {positive_class}"
        )

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall: {recall * 100:.2f}%")
        print(f"F1-score: {f1 * 100:.2f}%")

        print("\nConfusion Matrix:")

        print(
            confusion_matrix(
                actual_labels,
                predicted,
                labels=LABELS
            )
        )

        print("\nClassification Report:")

        print(
            classification_report(
                actual_labels,
                predicted,
                labels=LABELS,
                zero_division=0
            )
        )

    return results


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

def main():

    print("\n======================================")
    print("ORTHOPAEDIC FOUR CNN MODEL COMPARISON")
    print("======================================")

    images, actual_labels = load_test_data()

    print("\nTEST DATASET")
    print("Total images:", len(images))
    print("Abnormal:", np.sum(actual_labels == "Abnormal"))
    print("Normal:", np.sum(actual_labels == "Normal"))

    final_results = {}

    for name, folder in MODEL_FOLDERS.items():

        if not folder.is_dir():

            print("\nMODEL FOLDER NOT FOUND:", folder)
            continue

        try:

            final_results[name] = evaluate_model(
                name,
                folder,
                images,
                actual_labels
            )

        except Exception as error:

            print("\nERROR IN:", name)
            print(type(error).__name__, str(error))

    print("\n======================================")
    print("FINAL FOUR MODEL COMPARISON")
    print("======================================")

    for name, mappings in final_results.items():

        for mapping, metrics in mappings.items():

            print(f"\n{name} | >=0.5 means {mapping}")

            print(
                f"Accuracy: {metrics['accuracy']:.2f}% | "
                f"Precision: {metrics['precision']:.2f}% | "
                f"Recall: {metrics['recall']:.2f}% | "
                f"F1-score: {metrics['f1']:.2f}%"
            )

    print("\nALL MODEL TESTING COMPLETED")


if __name__ == "__main__":
    main()
