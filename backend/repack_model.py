
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

MODEL_DIR = Path(__file__).parent / "model"

SOURCE_DIR = MODEL_DIR / "orthopedic_mobilenetv2_final.keras"

OUTPUT_FILE = MODEL_DIR / "orthopedic_mobilenetv2_final_repacked.keras"

if not SOURCE_DIR.is_dir():
    raise FileNotFoundError(f"Extracted model folder not found: {SOURCE_DIR}")

with ZipFile(OUTPUT_FILE, "w", ZIP_DEFLATED) as archive:
    for file in SOURCE_DIR.rglob("*"):
        if file.is_file():
            archive.write(file, file.relative_to(SOURCE_DIR))

print("Model repackaged successfully!")
print("Saved at:", OUTPUT_FILE)
print("File size:", round(OUTPUT_FILE.stat().st_size / (1024 * 1024), 2), "MB")
