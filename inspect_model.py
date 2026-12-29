
from backend.cnn_predict import model

print("\n========== CNN MODEL LAYERS ==========")

for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.__class__.__name__)

print("\n========== MODEL INPUT/OUTPUT ==========")
print("Input:", model.input_shape)
print("Output:", model.output_shape)

print("\n========== NESTED MODEL LAYERS ==========")

for layer in model.layers:
    if hasattr(layer, "layers"):
        print(f"\nInside: {layer.name}")

        for sublayer in layer.layers:
            print(
                sublayer.name,
                sublayer.__class__.__name__
            )
