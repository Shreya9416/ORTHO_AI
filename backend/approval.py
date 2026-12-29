from sqlalchemy import text
from backend.database import SessionLocal


def is_doctor(doctor_id):
    """Return True only when the account belongs to a Doctor."""
    db = SessionLocal()
    try:
        row = db.execute(
            text("SELECT id FROM users WHERE id=:doctor_id AND role='Doctor'"),
            {"doctor_id": doctor_id},
        ).first()
        return row is not None
    finally:
        db.close()


def _report_query(where_clause):
    return text(f"""
        SELECT r.id AS report_id, r.id AS id, r.patient_id, r.xray_id,
               r.doctor_id, r.status, r.doctor_notes, r.pdf_path,
               u.name AS patient_name, u.username AS patient_username,
               u.email AS patient_email, p.age AS patient_age,
               p.gender AS patient_gender, p.phone AS patient_phone,
               xr.image_path AS image_path, pred.predicted_class,
               pred.confidence, pred.heatmap_path
        FROM reports r
        LEFT JOIN patients p ON p.id = r.patient_id
        LEFT JOIN users u ON u.id = p.user_id
        LEFT JOIN xray_records xr ON xr.id = r.xray_id
        LEFT JOIN predictions pred ON pred.xray_id = r.xray_id
        WHERE {where_clause}
        ORDER BY r.id DESC
    """)


def get_pending_reports(doctor_id=None):
    db = SessionLocal()
    try:
        if doctor_id is None:
            query, params = _report_query("r.status = 'Pending'"), {}
        else:
            query = _report_query("r.status = 'Pending' AND r.doctor_id = :doctor_id")
            params = {"doctor_id": doctor_id}
        return [dict(row) for row in db.execute(query, params).mappings().all()]
    finally:
        db.close()


def approve_report(report_id, doctor_id, doctor_notes=""):
    if not is_doctor(doctor_id):
        return False, "Only doctors can approve reports."
    db = SessionLocal()
    try:
        result = db.execute(text("""
            UPDATE reports SET status='Approved', doctor_id=:doctor_id, doctor_notes=:doctor_notes, approved_at=CURRENT_TIMESTAMP
            WHERE id=:report_id AND status='Pending' AND doctor_id=:doctor_id
        """), {"report_id": report_id, "doctor_id": doctor_id, "doctor_notes": doctor_notes})
        if result.rowcount == 0:
            db.rollback()
            return False, "Report not found, not assigned to you, or already reviewed."
        db.commit()
        return True, "Report approved successfully!"
    except Exception as error:
        db.rollback()
        return False, f"Approval failed: {error}"
    finally:
        db.close()


def reject_report(report_id, doctor_id, doctor_notes=""):
    if not is_doctor(doctor_id):
        return False, "Only doctors can reject reports."
    db = SessionLocal()
    try:
        result = db.execute(text("""
            UPDATE reports SET status='Rejected', doctor_id=:doctor_id, doctor_notes=:doctor_notes, approved_at=NULL
            WHERE id=:report_id AND status='Pending' AND doctor_id=:doctor_id
        """), {"report_id": report_id, "doctor_id": doctor_id, "doctor_notes": doctor_notes})
        if result.rowcount == 0:
            db.rollback()
            return False, "Report not found, not assigned to you, or already reviewed."
        db.commit()
        return True, "Report rejected successfully!"
    except Exception as error:
        db.rollback()
        return False, f"Rejection failed: {error}"
    finally:
        db.close()


def get_report(report_id):
    db = SessionLocal()
    try:
        row = db.execute(_report_query("r.id = :report_id").bindparams(report_id=report_id), {}).mappings().first()
        return dict(row) if row else None
    finally:
        db.close()
