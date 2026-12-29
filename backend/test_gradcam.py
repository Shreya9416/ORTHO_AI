
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from backend.cnn_predict import model, predict_xray
from frontend.explainability.gradcam import (
    generate_gradcam,
    create_gradcam_overlay
)

# Test image
image_path = Path("dataset/test/Abnormal/Abnormal_0.jpg")

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Load original image
image = Image.open(image_path).convert("RGB")

# Get prediction from actual project pipeline
prediction = predict_xray(image_path)

print("\nCNN PREDICTION")
print("----------------------")
print("Class:", prediction["predicted_class"])
print("Confidence:", prediction["confidence"] * 100, "%")

# Prepare input using the SAME resizing method as cnn_predict.py
image_array = np.asarray(image, dtype=np.float32)

image_tensor = tf.convert_to_tensor(image_array)

image_tensor = tf.image.resize(
    image_tensor,
    (224, 224),
    method="bilinear"
)

image_array = tf.expand_dims(image_tensor, axis=0)

# Reuse the exact predicted class index
pred_index = prediction["predicted_index"]

# Generate Grad-CAM
heatmap = generate_gradcam(
    model,
    image_array,
    pred_index=pred_index
)

# Create overlay
overlay = create_gradcam_overlay(
    image,
    heatmap
)

# Save result
output_dir = Path("outputs/gradcam")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "gradcam_test_verified.jpg"

Image.fromarray(overlay).save(output_path)

print("\nGrad-CAM generated successfully!")
print("Predicted class:", prediction["predicted_class"])
print("Saved at:", output_path.resolve())
