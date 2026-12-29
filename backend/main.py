import re
from pathlib import Path
from io import BytesIO

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    Header,
    HTTPException,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr
from sqlalchemy import text

from backend.database import SessionLocal
from backend.auth import login_user, register_user
from backend.patient import (
    create_patient,
    get_patient,
    get_all_patients,
    add_patient,
)
from backend.xray_pipeline import upload_and_predict_xray
from backend.approval import (
    get_pending_reports,
    approve_report,
    reject_report,
    get_report,
)
from backend.pdf_report import generate_pdf_report


# ==========================================
# PROJECT CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
GRADCAM_DIR = BASE_DIR / "outputs" / "gradcam"


# ==========================================
# FASTAPI APPLICATION
# ==========================================
app = FastAPI(
    title="ORTHO-AI API",
    description="Orthopaedic X-ray Analysis System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# REQUEST MODELS
# ==========================================
class LoginRequest(BaseModel):
    username: str
    password: str
    role: str


class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    username: str | None = None


class PatientRegistrationRequest(BaseModel):
    full_name: str
    username: str
    email: EmailStr
    password: str
    age: int
    gender: str
    phone: str = ""
    notes: str = ""


class PatientProfileRequest(BaseModel):
    age: int
    gender: str
    phone: str


class ReviewRequest(BaseModel):
    doctor_notes: str = ""


# ==========================================
# ROLE VALIDATION
# ==========================================
def check_user_role(user_id, allowed_roles):
    db = SessionLocal()
    try:
        result = db.execute(
            text("SELECT role FROM users WHERE id = :id"),
            {"id": user_id},
        ).first()

        if not result or result[0] not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission for this action.",
            )
    finally:
        db.close()


# ==========================================
# HOME AND HEALTH
# ==========================================
@app.get("/")
def home():
    return {
        "message": "ORTHO-AI Backend is running!",
        "status": "success",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# ==========================================
# USER AUTHENTICATION
# ==========================================
@app.post("/register")
def register(request: RegisterRequest):
    success, message = register_user(
        name=request.name,
        email=request.email,
        password=request.password,
        username=request.username,
    )

    if not success:
        raise HTTPException(status_code=400, detail=message)

    return {"success": True, "message": message}


@app.post("/login")
def login(request: LoginRequest):
    result = login_user(
        username=request.username,
        password=request.password,
        expected_role=request.role,
    )

    if not result["success"]:
        raise HTTPException(status_code=401, detail=result["message"])

    return result


# ==========================================
# TECHNICIAN - REGISTER NEW PATIENT
# ==========================================
@app.post("/patients")
def register_new_patient(
    request: PatientRegistrationRequest,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Technician"])

    success, result = create_patient(
        name=request.full_name,
        username=request.username,
        email=request.email,
        password=request.password,
        age=request.age,
        gender=request.gender,
        phone=request.phone,
    )

    if not success:
        raise HTTPException(status_code=400, detail=result)

    return {
        "success": True,
        "message": "Patient registered successfully.",
        "patient": result,
    }


# ==========================================
# TECHNICIAN - GET ALL PATIENTS
# ==========================================
@app.get("/patients")
def list_patients(x_user_id: int = Header(..., alias="X-User-ID")):
    check_user_role(x_user_id, ["Technician"])
    return {"success": True, "patients": get_all_patients()}


# ==========================================
# PATIENT PROFILE
# ==========================================
@app.post("/patients/{user_id}")
def create_patient_profile(user_id: int, request: PatientProfileRequest):
    check_user_role(user_id, ["Patient"])

    success, result = add_patient(
        user_id,
        request.age,
        request.gender,
        request.phone,
    )

    if not success:
        raise HTTPException(status_code=400, detail=str(result))

    return {
        "success": True,
        "patient_id": result,
        "message": "Patient profile created successfully.",
    }


@app.get("/patients/{user_id}")
def patient_profile(
    user_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Patient"])
    if x_user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only view your own profile.")
    patient = get_patient(user_id)

    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found.")

    return patient


# ==========================================
# X-RAY UPLOAD AND AI PREDICTION
# ==========================================
@app.post("/upload-xray")
async def upload_xray_api(
    patient_id: int = Form(...),
    file: UploadFile = File(...),
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Technician"])

    image_data = await file.read()
    image_file = BytesIO(image_data)

    success, result = upload_and_predict_xray(patient_id, image_file)

    if not success:
        raise HTTPException(status_code=400, detail=result)

    return result


# ==========================================
# GRAD-CAM IMAGE DISPLAY
# ==========================================
@app.get("/gradcam/{filename}")
def display_gradcam(filename: str):
    # Accept only generated files named xray_<id>_gradcam.jpg.
    if not re.fullmatch(r"xray_\d+_gradcam\.jpg", filename):
        raise HTTPException(status_code=400, detail="Invalid Grad-CAM filename.")

    heatmap_path = GRADCAM_DIR / filename

    if not heatmap_path.is_file():
        raise HTTPException(status_code=404, detail="Grad-CAM image not found.")

    return FileResponse(
        path=str(heatmap_path),
        media_type="image/jpeg",
        filename=filename,
    )


# ==========================================
# DOCTOR - PENDING REPORTS
# ==========================================
@app.get("/doctor/pending-reports")
def pending_reports(x_user_id: int = Header(..., alias="X-User-ID")):
    check_user_role(x_user_id, ["Doctor"])
    return get_pending_reports(doctor_id=x_user_id)


# ==========================================
# DOCTOR - APPROVE REPORT
# ==========================================
@app.post("/doctor/approve/{report_id}")
def approve(
    report_id: int,
    request: ReviewRequest,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Doctor"])

    success, message = approve_report(
        report_id,
        x_user_id,
        request.doctor_notes,
    )

    if not success:
        raise HTTPException(status_code=400, detail=message)

    return {"success": True, "message": message}


# ==========================================
# DOCTOR - REJECT REPORT
# ==========================================
@app.post("/doctor/reject/{report_id}")
def reject(
    report_id: int,
    request: ReviewRequest,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Doctor"])

    success, message = reject_report(
        report_id,
        x_user_id,
        request.doctor_notes,
    )

    if not success:
        raise HTTPException(status_code=400, detail=message)

    return {"success": True, "message": message}


# ==========================================
# DOCTOR - ORIGINAL X-RAY AND GRAD-CAM IMAGES
# ==========================================

def _doctor_report_image_path(report_id: int, doctor_id: int, image_kind: str):
    """Resolve an image only when the report is assigned to this doctor."""
    db = SessionLocal()
    try:
        row = db.execute(
            text("""
                SELECT xr.image_path AS image_path,
                       pred.heatmap_path AS heatmap_path
                FROM reports r
                LEFT JOIN xray_records xr ON xr.id = r.xray_id
                LEFT JOIN predictions pred ON pred.xray_id = r.xray_id
                WHERE r.id = :report_id AND r.doctor_id = :doctor_id
                LIMIT 1
            """),
            {"report_id": report_id, "doctor_id": doctor_id}
        ).mappings().first()
    finally:
        db.close()

    if not row:
        raise HTTPException(status_code=404, detail="Assigned report not found.")

    stored_path = row["image_path"] if image_kind == "xray" else row["heatmap_path"]
    if not stored_path:
        raise HTTPException(status_code=404, detail="Image path is not available.")

    candidate = (BASE_DIR / str(stored_path)).resolve()
    try:
        candidate.relative_to(BASE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image path.")

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Image file not found on server.")
    return candidate


@app.get("/doctor/report/{report_id}/xray")
def doctor_report_xray(
    report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID")
):
    check_user_role(x_user_id, ["Doctor"])
    path = _doctor_report_image_path(report_id, x_user_id, "xray")
    return FileResponse(path=str(path), media_type="image/jpeg")


@app.get("/doctor/report/{report_id}/gradcam")
def doctor_report_gradcam(
    report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID")
):
    check_user_role(x_user_id, ["Doctor"])
    path = _doctor_report_image_path(report_id, x_user_id, "gradcam")
    return FileResponse(path=str(path), media_type="image/jpeg")


# ==========================================
# PATIENT - APPROVED REPORT HISTORY AND FILES
# ==========================================

def _patient_report_record(user_id: int, report_id: int):
    """Return a report only when it belongs to this patient and is approved."""
    db = SessionLocal()
    try:
        row = db.execute(
            text("""
                SELECT r.id AS report_id, r.patient_id, r.xray_id,
                       r.status, r.doctor_notes, r.pdf_path,
                       xr.image_path, xr.upload_date,
                       pred.predicted_class, pred.confidence, pred.heatmap_path
                FROM reports r
                JOIN patients p ON p.id = r.patient_id
                LEFT JOIN xray_records xr ON xr.id = r.xray_id
                LEFT JOIN predictions pred ON pred.xray_id = r.xray_id
                WHERE p.user_id = :user_id
                  AND r.id = :report_id
                  AND r.status = 'Approved'
                LIMIT 1
            """),
            {"user_id": user_id, "report_id": report_id},
        ).mappings().first()
        return dict(row) if row else None
    finally:
        db.close()


def _safe_patient_file(stored_path: str):
    if not stored_path:
        raise HTTPException(status_code=404, detail="File is not available.")
    candidate = (BASE_DIR / str(stored_path)).resolve()
    try:
        candidate.relative_to(BASE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found on server.")
    return candidate


@app.get("/patients/{user_id}/reports")
def patient_report_history(
    user_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Patient"])
    if x_user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only view your own reports.")

    db = SessionLocal()
    try:
        rows = db.execute(
            text("""
                SELECT r.id AS report_id, r.patient_id, r.xray_id,
                       r.status, r.doctor_notes, xr.upload_date,
                       pred.predicted_class, pred.confidence
                FROM reports r
                JOIN patients p ON p.id = r.patient_id
                LEFT JOIN xray_records xr ON xr.id = r.xray_id
                LEFT JOIN predictions pred ON pred.xray_id = r.xray_id
                WHERE p.user_id = :user_id AND r.status = 'Approved'
                ORDER BY r.id DESC
            """),
            {"user_id": user_id},
        ).mappings().all()
        return {"success": True, "reports": [dict(row) for row in rows]}
    finally:
        db.close()


def _get_patient_report_file(user_id: int, report_id: int, kind: str):
    check_user_role(user_id, ["Patient"])
    record = _patient_report_record(user_id, report_id)
    if not record:
        raise HTTPException(status_code=404, detail="Approved report not found for this patient.")
    stored = record.get("image_path") if kind == "xray" else record.get("heatmap_path")
    path = _safe_patient_file(stored)
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path=str(path), media_type=media_type)


@app.get("/patients/{user_id}/reports/{report_id}/xray")
def patient_report_xray(
    user_id: int, report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    if x_user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only view your own reports.")
    return _get_patient_report_file(user_id, report_id, "xray")


@app.get("/patients/{user_id}/reports/{report_id}/gradcam")
def patient_report_gradcam(
    user_id: int, report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    if x_user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only view your own reports.")
    return _get_patient_report_file(user_id, report_id, "gradcam")


@app.get("/patients/{user_id}/reports/{report_id}/pdf")
def patient_report_pdf(
    user_id: int, report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Patient"])
    if x_user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only download your own reports.")
    record = _patient_report_record(user_id, report_id)
    if not record:
        raise HTTPException(status_code=404, detail="Approved report not found for this patient.")

    success, result = generate_pdf_report(report_id)
    if not success:
        raise HTTPException(status_code=400, detail=result)
    pdf_path = _safe_patient_file(result.get("pdf_path"))
    return FileResponse(
        path=str(pdf_path), media_type="application/pdf",
        filename=f"ORTHO_AI_Report_{report_id}.pdf",
    )


# ==========================================
# PDF REPORT GENERATION AND DOWNLOAD
# ==========================================
@app.get("/doctor/report/{report_id}/pdf")
def download_report_pdf(
    report_id: int,
    x_user_id: int = Header(..., alias="X-User-ID"),
):
    check_user_role(x_user_id, ["Doctor"])

    report = get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")

    if report["doctor_id"] != x_user_id:
        raise HTTPException(
            status_code=403,
            detail="This report is not assigned to you.",
        )

    success, result = generate_pdf_report(report_id)
    if not success:
        raise HTTPException(status_code=400, detail=result)

    pdf_path = BASE_DIR / result["pdf_path"]
    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Generated PDF file not found.")

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )
