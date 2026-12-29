
import numpy as np
from pathlib import Path
from PIL import Image

from backend.cnn_predict import model, predict_xray
from frontend.explainability.gradcam import (
    generate_gradcam,
    create_gradcam_overlay
)

image_path = Path("dataset/test/Abnormal/Abnormal_0.jpg")

image = Image.open(image_path).convert("RGB")

prediction = predict_xray(image_path)

print("\nCNN PREDICTION")
print("----------------------")
print("Class:", prediction["predicted_class"])
print("Confidence:", prediction["confidence"] * 100, "%")

resized = image.resize((224, 224))

image_array = np.asarray(
    resized, dtype=np.float32
)

image_array = np.expand_dims(image_array, axis=0)

pred_index = int(np.argmax(
    model.predict(image_array, verbose=0)[0]
))

heatmap = generate_gradcam(
    model,
    image_array,
    pred_index=pred_index
)

overlay = create_gradcam_overlay(
    image,
    heatmap
)

output_dir = Path("outputs/gradcam")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "gradcam_test_verified.jpg"

Image.fromarray(overlay).save(output_path)

print("\nGrad-CAM generated successfully!")
print("Saved at:", output_path.resolve())
