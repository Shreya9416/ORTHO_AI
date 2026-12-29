
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sqlalchemy import text

from backend.xray import upload_xray
from backend.cnn_predict import predict_xray, model, CLASS_NAMES
from backend.prediction import save_prediction
from backend.database import SessionLocal

from frontend.explainability.gradcam import (
    generate_gradcam,
    create_gradcam_overlay
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

GRADCAM_DIR = BASE_DIR / "outputs" / "gradcam"


# ==========================================
# CREATE PENDING DOCTOR REPORT
# ==========================================

def create_pending_report(patient_id, xray_id):

    db = SessionLocal()

    try:
        doctor = db.execute(
            text("""
                SELECT id
                FROM users
                WHERE role = 'Doctor'
                ORDER BY id
                LIMIT 1
            """)
        ).first()

        if not doctor:
            raise ValueError("No Doctor account found.")

        result = db.execute(
            text("""
                INSERT INTO reports
                (patient_id, xray_id, doctor_id, status)
                VALUES
                (:patient_id, :xray_id, :doctor_id, 'Pending')
            """),
            {
                "patient_id": patient_id,
                "xray_id": xray_id,
                "doctor_id": doctor[0]
            }
        )

        db.commit()

        return result.lastrowid

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


# ==========================================
# UPLOAD AND PREDICT X-RAY
# ==========================================

def upload_and_predict_xray(patient_id, image_file):

    # 1. Upload original X-ray
    upload_success, upload_result = upload_xray(
        patient_id,
        image_file
    )

    if not upload_success:
        return False, {
            "stage": "upload",
            "error": upload_result
        }

    xray_id = upload_result["xray_id"]

    image_path = (
        BASE_DIR / upload_result["image_path"]
    ).resolve()

    # Ensure image belongs to project directory
    try:
        image_path.relative_to(BASE_DIR.resolve())
    except ValueError:
        return False, {
            "stage": "upload",
            "error": "Invalid uploaded image path."
        }

    if not image_path.is_file():
        return False, {
            "stage": "upload",
            "error": "Uploaded X-ray image not found."
        }

    try:

        # ==================================
        # 2. MOBILE NET V2 PREDICTION
        # ==================================

        prediction_result = predict_xray(
            image_path
        )

        predicted_class = prediction_result[
            "predicted_class"
        ]

        confidence = prediction_result[
            "confidence"
        ]

        probabilities = prediction_result[
            "probabilities"
        ]

        # Verify predicted class
        if predicted_class not in ("Normal", "Abnormal"):
            raise ValueError("Invalid predicted class.")

        # Find output index
        pred_index = int(
            prediction_result["predicted_index"]
        )

        if CLASS_NAMES[str(pred_index)] != predicted_class:
            raise ValueError("Prediction class mapping mismatch.")

        # ==================================
        # 3. PREPARE IMAGE FOR GRAD-CAM
        # ==================================

        original_image = Image.open(
            image_path
        ).convert("RGB")

        image_array = np.asarray(
            original_image,
            dtype=np.float32
        )

        image_tensor = tf.convert_to_tensor(
            image_array
        )

        image_tensor = tf.image.resize(
            image_tensor,
            (224, 224),
            method="bilinear"
        )

        image_array = tf.expand_dims(
            image_tensor,
            axis=0
        ).numpy()

        # ==================================
        # 4. GENERATE GRAD-CAM
        # ==================================

        heatmap = generate_gradcam(
            model,
            image_array,
            pred_index=pred_index
        )

        # ==================================
        # 5. CREATE GRAD-CAM OVERLAY
        # ==================================

        overlay = create_gradcam_overlay(
            original_image,
            heatmap
        )

        # ==================================
        # 6. SAVE HEATMAP
        # ==================================

        GRADCAM_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        heatmap_filename = (
            f"xray_{xray_id}_gradcam.jpg"
        )

        heatmap_file = (
            GRADCAM_DIR / heatmap_filename
        )

        Image.fromarray(
            overlay.astype(np.uint8)
        ).save(
            heatmap_file,
            format="JPEG"
        )

        relative_heatmap_path = (
            f"outputs/gradcam/{heatmap_filename}"
        )

        # ==================================
        # 7. SAVE PREDICTION
        # ==================================

        save_success, save_result = save_prediction(
            xray_id=xray_id,
            predicted_class=predicted_class,
            confidence=confidence,
            heatmap_path=relative_heatmap_path
        )

        if not save_success:
            raise RuntimeError(
                f"Prediction database save failed: {save_result}"
            )

        # ==================================
        # 8. CREATE DOCTOR REPORT
        # ==================================

        report_id = create_pending_report(
            patient_id=patient_id,
            xray_id=xray_id
        )

        # ==================================
        # 9. RETURN RESULTS
        # ==================================

        explanation = (
            "Grad-CAM highlights image regions that influenced "
            "the model prediction. It is not an independent "
            "diagnosis. Doctor review is required."
        )

        return True, {
            "xray_id": xray_id,
            "image_path": upload_result["image_path"],
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "prediction_id": save_result["prediction_id"],
            "heatmap_path": relative_heatmap_path,
            "explanation": explanation,
            "report_id": report_id,
            "report_status": "Pending",
            "message": (
                "X-ray prediction, Grad-CAM and doctor "
                "report created successfully!"
            )
        }

    except Exception as error:

        return False, {
            "stage": "processing",
            "xray_id": xray_id,
            "error": str(error),
            "message": (
                "X-ray was uploaded, but processing "
                "was incomplete."
            )
        }
