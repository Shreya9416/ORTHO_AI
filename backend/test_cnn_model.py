
from pathlib import Path
import tensorflow as tf

MODEL_PATH = (
    Path(__file__).parent
    / "model"
    / "orthopedic_mobilenetv2_final_repacked.keras"
)

print("Loading CNN model...")

try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("\nCNN MODEL LOADED SUCCESSFULLY!")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    model.summary()

    print("\n--- PREPROCESSING LAYER ---")

    for layer in model.layers:
        if "rescaling" in layer.name.lower():
            print("Layer:", layer.name)
            print("Configuration:", layer.get_config())

    print("\n--- FINAL OUTPUT LAYER ---")
    print("Layer:", model.layers[-1].name)
    print(
        "Activation:",
        model.layers[-1].get_config().get("activation")
    )

except Exception as error:
    print("\nMODEL LOADING FAILED!")
    print(type(error).__name__, error)
