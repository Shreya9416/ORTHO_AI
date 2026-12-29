from backend.cnn_predict import model

print("\n========== RESCALING CONFIGURATION ==========")

for layer in model.layers:
    if layer.__class__.__name__ == "Rescaling":
        print("Layer:", layer.name)
        print("Scale:", layer.scale)
        print("Offset:", layer.offset)
        print("Config:", layer.get_config())

print("\n========== AUGMENTATION CONFIGURATION ==========")

for layer in model.layers:
    if layer.__class__.__name__ == "Sequential":
        for sublayer in layer.layers:
            print(sublayer.name, sublayer.get_config())

print("\n========== COMPLETE ==========")