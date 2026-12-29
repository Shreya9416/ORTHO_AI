
from sqlalchemy import text
from backend.database import SessionLocal


# =====================================
# SAVE CNN PREDICTION
# =====================================

def save_prediction(
    xray_id,
    predicted_class,
    confidence,
    heatmap_path=None
):
    """Save MobileNetV2 prediction for an uploaded X-ray."""

    if not isinstance(xray_id, int) or xray_id <= 0:
        return False, "Invalid X-ray ID."

    if predicted_class not in ("Normal", "Abnormal"):
        return False, "Invalid prediction class."

    if (
        not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        return False, "Confidence must be between 0 and 1."

    db = SessionLocal()

    try:

        query = text("""
            INSERT INTO predictions
            (xray_id, predicted_class, confidence, heatmap_path)
            VALUES
            (:xray_id, :predicted_class, :confidence, :heatmap_path)
        """)

        result = db.execute(
            query,
            {
                "xray_id": xray_id,
                "predicted_class": predicted_class,
                "confidence": float(confidence),
                "heatmap_path": heatmap_path
            }
        )

        db.commit()

        return True, {
            "prediction_id": result.lastrowid,
            "message": "Prediction saved successfully!"
        }

    except Exception as error:

        db.rollback()

        return False, (
            f"Could not save prediction: {error}"
        )

    finally:
        db.close()


# =====================================
# GET CNN PREDICTION
# =====================================

def get_prediction(xray_id):
    """Retrieve the latest prediction for an X-ray."""

    db = SessionLocal()

    try:

        query = text("""
            SELECT
                id,
                xray_id,
                predicted_class,
                confidence,
                heatmap_path
            FROM predictions
            WHERE xray_id = :xray_id
            ORDER BY id DESC
            LIMIT 1
        """)

        record = db.execute(
            query,
            {"xray_id": xray_id}
        ).mappings().first()

        return dict(record) if record else None

    finally:
        db.close()
