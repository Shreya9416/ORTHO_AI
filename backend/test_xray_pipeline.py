
from pathlib import Path
from io import BytesIO

from backend.xray_pipeline import upload_and_predict_xray


BASE_DIR = Path(__file__).resolve().parent.parent

TEST_IMAGE = (
    BASE_DIR
    / "dataset"
    / "xkt857dsxk-1"
    / "ImagesOriginalSize"
    / "SpondFinal"
    / "N1, Olisthesis L5-S1, F, 34 yrs.jpg"
)

# Existing test patient from your database
PATIENT_ID = 1

print("\n========== ORTHO-AI PIPELINE TEST ==========")

try:
    # Read the X-ray image
    image_data = TEST_IMAGE.read_bytes()
    image_file = BytesIO(image_data)

    # Upload, predict and save
    success, result = upload_and_predict_xray(
        PATIENT_ID,
        image_file
    )

    if success:
        print("\nPIPELINE SUCCESSFUL!")

        print("X-ray ID:", result["xray_id"])
        print("Prediction ID:", result["prediction_id"])
        print("Image path:", result["image_path"])
        print("Predicted class:", result["predicted_class"])
        print(
            "Confidence:",
            f'{result["confidence"] * 100:.2f}%'
        )

        print("\nProbabilities:")
        for name, probability in result["probabilities"].items():
            print(f"{name}: {probability * 100:.2f}%")

        print("\n", result["message"])

    else:
        print("\nPIPELINE FAILED!")
        print(result)

except Exception as error:
    print("\nTEST FAILED!")
    print(type(error).__name__, error)

print("\n========== TEST COMPLETED ==========")
