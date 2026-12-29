
from backend.cnn_predict import model

print("\n========== MODEL ARCHITECTURE ==========")

model.summary()

print("\n========== MAIN MODEL LAYERS ==========")

for i, layer in enumerate(model.layers):
    print(
        i,
        layer.name,
        layer.__class__.__name__,
        getattr(layer, "output_shape", "Not available")
    )

print("\n========== MOBILENETV2 INTERNAL LAYERS ==========")

for layer in model.layers:

    if hasattr(layer, "layers"):

        print("\nNested model:", layer.name)

        for i, sublayer in enumerate(layer.layers):

            print(
                i,
                sublayer.name,
                sublayer.__class__.__name__
            )

print("\n========== MODEL CONFIGURATION ==========")

print("Input:", model.input_shape)
print("Output:", model.output_shape)
print("Number of classes:", model.output_shape[-1])

print("\n========== CHECK COMPLETE ==========")
