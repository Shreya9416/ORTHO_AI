
from pathlib import Path
import sys

from backend.cnn_predict import predict_xray

# Project root directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# X-ray image is inside backend/test/
IMAGE_PATH = PROJECT_DIR / "backend" / "test" / "gradcam_test.jpeg"


def main():
    print("\n========== ORTHO_AI PREDICTION TEST ==========")

    if not IMAGE_PATH.is_file():
        print("ERROR: X-ray image not found!")
        print("Expected path:", IMAGE_PATH)
        sys.exit(1)

    print("Image found:", IMAGE_PATH)

    try:
        result = predict_xray(IMAGE_PATH)

        print("\n========== PREDICTION RESULT ==========")
        print("Predicted class:", result["predicted_class"])
        print("Class index:", result["predicted_index"])
        print(f"Confidence: {result['confidence'] * 100:.2f}%")

        print("\nClass probabilities:")

        for class_name, probability in result["probabilities"].items():
            print(f"{class_name}: {probability * 100:.2f}%")

        print("\nX-ray prediction completed successfully!")

    except Exception as error:
        print("\nPREDICTION FAILED:", error)
        raise


if __name__ == "__main__":
    main()
