
from pathlib import Path
from io import BytesIO
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from sqlalchemy import text

from backend.database import SessionLocal

# Project upload directory
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"

# Supported image formats and extensions
ALLOWED_FORMATS = {
    "JPEG": (".jpg", ".jpeg"),
    "PNG": (".png",)
}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def upload_xray(patient_id, image_file):
    """Validate and save an X-ray image."""

    if not isinstance(patient_id, int) or patient_id <= 0:
        return False, "Invalid patient ID."

    db = None
    file_path = None

    try:
        image_data = image_file.getvalue()

        if not image_data:
            return False, "Please select an image."

        if len(image_data) > MAX_FILE_SIZE:
            return False, "Image must be 10 MB or smaller."

        # Validate actual image format
        with Image.open(BytesIO(image_data)) as image:
            image_format = image.format
            image.verify()

        if image_format not in ALLOWED_FORMATS:
            return False, "Only JPG, JPEG and PNG images are allowed."

        # Choose a supported extension
        extension = ALLOWED_FORMATS[image_format][0]

        filename = f"{uuid4().hex}{extension}"

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        file_path = UPLOAD_DIR / filename
        relative_path = f"uploads/{filename}"

        # Save original image bytes without changing image content
        file_path.write_bytes(image_data)

        db = SessionLocal()

        query = text("""
            INSERT INTO xray_records (patient_id, image_path)
            VALUES (:patient_id, :image_path)
        """)

        result = db.execute(query, {
            "patient_id": patient_id,
            "image_path": relative_path
        })

        db.commit()

        return True, {
            "xray_id": result.lastrowid,
            "image_path": relative_path,
            "message": "X-ray uploaded successfully!"
        }

    except (UnidentifiedImageError, OSError, ValueError):
        if db:
            db.rollback()

        if file_path and file_path.exists():
            file_path.unlink()

        return False, "Invalid or corrupted image file."

    except Exception as error:
        if db:
            db.rollback()

        if file_path and file_path.exists():
            file_path.unlink()

        return False, f"X-ray upload failed: {error}"

    finally:
        if db:
            db.close()


def get_patient_xrays(patient_id):
    """Retrieve X-ray history for a patient."""

    db = SessionLocal()

    try:
        query = text("""
            SELECT id, patient_id, image_path, upload_date
            FROM xray_records
            WHERE patient_id = :patient_id
            ORDER BY upload_date DESC
        """)

        records = db.execute(
            query, {"patient_id": patient_id}
        ).mappings().all()

        return [dict(record) for record in records]

    finally:
        db.close()
