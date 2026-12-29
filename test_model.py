
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

model = tf.keras.models.load_model(
    "backend/model/orthopedic_mobilenetv2_final_repacked.keras",
    compile=False
)

class_names = ["Abnormal", "Normal"]

test_images = [
    ("Normal", "dataset/test/Normal/Normal_0.jpg"),
    ("Abnormal", "dataset/test/Abnormal/Abnormal_0.jpg")
]

for actual, path in test_images:
    image = Image.open(path).convert("RGB").resize((224, 224))
    x = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)

    probabilities = model.predict(x, verbose=0)[0]
    predicted = class_names[int(np.argmax(probabilities))]

    print("\nActual:", actual)
    print("Predicted:", predicted)
    print("Abnormal:", round(float(probabilities[0]) * 100, 2), "%")
    print("Normal:", round(float(probabilities[1]) * 100, 2), "%")
