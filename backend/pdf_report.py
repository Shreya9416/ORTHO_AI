from pathlib import Path
from uuid import uuid4
from xml.sax.saxutils import escape
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, KeepTogether, HRFlowable
)
from PIL import Image as PILImage
from sqlalchemy import text

from backend.database import SessionLocal

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "generated_reports"


def _safe_image_path(stored_path):
    if not stored_path:
        return None
    candidate = (BASE_DIR / str(stored_path)).resolve()
    try:
        candidate.relative_to(BASE_DIR.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _paragraph(value, style):
    return Paragraph(escape(str(value if value is not None else "N/A")), style)


def _image_flowable(path, max_width=78 * mm, max_height=92 * mm):
    if not path:
        return Paragraph("Image not available", getSampleStyleSheet()["Italic"])
    try:
        with PILImage.open(path) as im:
            width, height = im.size
        scale = min(max_width / width, max_height / height)
        return RLImage(str(path), width=width * scale, height=height * scale)
    except Exception:
        return Paragraph("Image could not be embedded", getSampleStyleSheet()["Italic"])


def generate_pdf_report(report_id):
    db = SessionLocal()
    pdf_path = None
    try:
        query = text("""
            SELECT
                r.id AS report_id, r.patient_id, r.status, r.doctor_notes,
                r.doctor_id, r.approved_at,
                p.age, p.gender, p.phone,
                patient_user.name AS patient_name,
                patient_user.email AS patient_email,
                doctor_user.name AS doctor_name,
                x.id AS xray_id, x.image_path AS image_path, x.upload_date,
                pr.predicted_class, pr.confidence, pr.heatmap_path
            FROM reports r
            JOIN patients p ON r.patient_id = p.id
            JOIN users patient_user ON p.user_id = patient_user.id
            JOIN xray_records x ON r.xray_id = x.id
            LEFT JOIN users doctor_user ON r.doctor_id = doctor_user.id
            LEFT JOIN predictions pr ON x.id = pr.xray_id
            WHERE r.id = :report_id
            ORDER BY pr.id DESC
            LIMIT 1
        """)
        record = db.execute(query, {"report_id": report_id}).mappings().first()
        if record is None:
            return False, "Report record not found."
        if record["status"] != "Approved":
            return False, "Only approved reports can generate PDF."
        if record["predicted_class"] is None:
            return False, "No prediction found for this X-ray."

        original_path = _safe_image_path(record["image_path"])
        heatmap_path = _safe_image_path(record["heatmap_path"])
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"ORTHO_AI_Report_{report_id}_{uuid4().hex[:8]}.pdf"
        pdf_path = REPORT_DIR / filename

        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
                                  textColor=colors.HexColor("#12345A"), fontSize=19, leading=24, spaceAfter=5))
        styles.add(ParagraphStyle(name="Subtle", parent=styles["Normal"], textColor=colors.HexColor("#53657D"),
                                  fontSize=8, leading=11))
        styles.add(ParagraphStyle(name="SectionBlue", parent=styles["Heading2"], textColor=colors.HexColor("#145D83"),
                                  fontSize=12, leading=15, spaceBefore=10, spaceAfter=7))
        styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=9, leading=13))

        document = SimpleDocTemplate(
            str(pdf_path), pagesize=A4,
            rightMargin=17 * mm, leftMargin=17 * mm,
            topMargin=15 * mm, bottomMargin=16 * mm,
            title=f"ORTHO-AI Medical Report {report_id}",
            author="ORTHO-AI Academic Project"
        )
        story = [
            Paragraph("ORTHO-AI MEDICAL REPORT", styles["ReportTitle"]),
            Paragraph("AI-assisted spinal X-ray assessment", styles["Subtle"]),
            Spacer(1, 5 * mm),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#14A99C")),
            Spacer(1, 4 * mm),
            Paragraph("Patient Information", styles["SectionBlue"]),
        ]

        patient_rows = [
            ["Patient Name", record["patient_name"] or "N/A", "Patient ID", str(record["patient_id"])],
            ["Email", record["patient_email"] or "N/A", "Age", str(record["age"] or "N/A")],
            ["Gender", record["gender"] or "N/A", "Phone", record["phone"] or "N/A"],
            ["X-ray ID", str(record["xray_id"]), "Upload Date", str(record["upload_date"] or "N/A")],
        ]
        info_table = Table(patient_rows, colWidths=[27*mm, 62*mm, 25*mm, 62*mm])
        info_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF1F7")),
            ("BACKGROUND", (2,0), (2,-1), colors.HexColor("#EAF1F7")),
            ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CCD7E2")),
            ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
            ("FONTNAME", (2,0), (2,-1), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 8),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("LEFTPADDING", (0,0), (-1,-1), 6),
            ("RIGHTPADDING", (0,0), (-1,-1), 6),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        story += [info_table, Paragraph("AI Assessment", styles["SectionBlue"])]
        confidence = float(record["confidence"])
        confidence_text = f"{confidence * 100:.2f}%" if confidence <= 1 else f"{confidence:.2f}%"
        pred_rows = [["CNN Prediction", str(record["predicted_class"])], ["Model Confidence", confidence_text],
                     ["Report Status", "Approved"]]
        pred_table = Table(pred_rows, colWidths=[45*mm, 131*mm])
        pred_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF1F7")),
            ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#CCD7E2")),
            ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 9),
            ("PADDING", (0,0), (-1,-1), 7),
        ]))
        story += [pred_table, Paragraph("X-ray and Grad-CAM Visualisation", styles["SectionBlue"])]
        image_table = Table([
            [Paragraph("<b>Original X-ray</b>", styles["SmallBody"]),
             Paragraph("<b>Grad-CAM heatmap</b>", styles["SmallBody"])],
            [_image_flowable(original_path), _image_flowable(heatmap_path)],
        ], colWidths=[88*mm, 88*mm])
        image_table.setStyle(TableStyle([
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("ALIGN", (0,1), (-1,1), "CENTER"),
            ("BOX", (0,0), (-1,-1), .5, colors.HexColor("#D5E0EA")),
            ("INNERGRID", (0,0), (-1,-1), .4, colors.HexColor("#D5E0EA")),
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#F1F6FA")),
            ("PADDING", (0,0), (-1,-1), 7),
        ]))
        story += [image_table, Paragraph("Grad-CAM highlights image regions that influenced the CNN prediction. It does not independently confirm a medical abnormality.", styles["Subtle"]),
                  Paragraph("Doctor's Review", styles["SectionBlue"]),
                  Paragraph(f"<b>Reviewing Doctor:</b> {_paragraph(record['doctor_name'] or 'N/A', styles['SmallBody']).getPlainText()}", styles["SmallBody"]),
                  Paragraph(f"<b>Clinical Notes:</b> {escape(str(record['doctor_notes'] or 'No additional notes provided.'))}", styles["SmallBody"]),
                  Paragraph(f"<b>Approval Date:</b> {escape(str(record['approved_at'] or 'Not recorded'))}", styles["SmallBody"]),
                  Spacer(1, 7*mm),
                  Paragraph("<b>Disclaimer:</b> This report is generated by an academic decision-support prototype. AI predictions and Grad-CAM visualisations are not a medical diagnosis and must not replace professional medical evaluation.", styles["Subtle"]),
                  Spacer(1, 3*mm),
                  Paragraph(f"Generated on {datetime.now().strftime('%d %B %Y, %I:%M %p')}", styles["Subtle"])]

        document.build(story)
        relative_path = str(pdf_path.relative_to(BASE_DIR))
        db.execute(text("UPDATE reports SET pdf_path=:pdf_path WHERE id=:report_id"),
                   {"pdf_path": relative_path, "report_id": report_id})
        db.commit()
        return True, {"message": "PDF report generated successfully!", "pdf_path": relative_path}
    except Exception as error:
        db.rollback()
        if pdf_path and pdf_path.exists():
            pdf_path.unlink()
        return False, f"PDF generation failed: {error}"
    finally:
        db.close()
