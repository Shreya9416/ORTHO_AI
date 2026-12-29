
from pathlib import Path
from io import BytesIO

from backend.xray_pipeline import upload_and_predict_xray

image_path = Path("dataset/test/Abnormal/Abnormal_0.jpg")

with open(image_path, "rb") as image:
    image_file = BytesIO(image.read())

success, result = upload_and_predict_xray(
    patient_id=1,
    image_file=image_file
)

print("\n========== PIPELINE TEST ==========")
print("Success:", success)

if success:
    print("X-ray ID:", result["xray_id"])
    print("Prediction:", result["predicted_class"])
    print("Confidence:", result["confidence"])
    print("Prediction ID:", result["prediction_id"])
    print("Heatmap:", result["heatmap_path"])
    print("Message:", result["message"])
else:
    print("Error:", result)

print("===================================")
