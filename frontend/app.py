
import os
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ORTHO-AI | Spinal X-ray Assessment",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

API_BASE = os.getenv(
    "ORTHO_API_URL",
    "https://ortho-ai-hxdo.onrender.com"
).rstrip("/")

TIMEOUT = 60


# ==========================================
# PROFESSIONAL UI DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg,#f4f8ff,#e9f7fb,#f4f1ff);
    color: #142746;
}

.block-container {
    padding: 1.7rem 2.2rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(112deg,#102b55,#145d83,#08a99d);
    padding: 24px 28px;
    border-radius: 22px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-family: Manrope;
    font-size: 2.3rem;
    font-weight: 800;
}

.hero p {
    color: #e0f7fa;
}

.section-title {
    font-family: Manrope;
    color: #102b55;
    font-size: 1.4rem;
    font-weight: 800;
}

.login-panel {
    background: white;
    border: 1px solid #cde8ee;
    border-radius: 22px;
    padding: 22px;
}

.hero-panel {
    background: linear-gradient(125deg,#102b55,#155b82,#08a99d);
    color: white;
    border-radius: 22px;
    padding: 30px;
    min-height: 330px;
}

.hero-panel h2 {
    color: white;
    font-family: Manrope;
    font-size: 2.2rem;
}

.hero-panel p {
    color: #e4f7ff;
    line-height: 1.6;
}

.feature-tile {
    background: white;
    border: 1px solid #d9eaf2;
    border-radius: 16px;
    padding: 15px;
    text-align: center;
    min-height: 110px;
}

div.stButton > button,
div.stDownloadButton > button,
div[data-testid="stFormSubmitButton"] button {
    border-radius: 11px;
    font-weight: 700;
    min-height: 2.7rem;
    border: 0;
    background: linear-gradient(100deg,#1454a0,#08bba5);
    color: white;
}

div.stForm {
    background: white;
    border: 1px solid #d7e7f2;
    border-radius: 17px;
    padding: 18px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #d7e9f4;
    padding: 15px;
    border-radius: 15px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#102b55,#135b78,#087f83);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.patient-welcome{background:linear-gradient(112deg,#102b55,#145d83,#08a99d);padding:28px 32px;border-radius:20px;color:#fff;margin:8px 0 24px;box-shadow:0 10px 28px rgba(16,43,85,.10)}
.patient-eyebrow{font-size:.72rem;font-weight:800;letter-spacing:2px;color:#a8fff0;margin-bottom:8px}
.patient-heading{font-family:Manrope,sans-serif;font-size:2rem;font-weight:800;color:#fff}
.patient-subtitle{color:#e4f7ff;margin-top:6px}
.patient-empty{background:#fff;border:1px solid #d7e7f2;border-radius:14px;padding:18px;color:#53657d;margin-top:10px}
.patient-report-banner{display:flex;justify-content:space-between;gap:12px;align-items:center;background:#eaf8f5;border:1px solid #c7eee4;border-radius:12px;padding:12px 16px;margin:10px 0 18px;color:#126b5c}
.patient-report-banner span{font-size:.85rem;color:#426b66}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

def init_state():

    defaults = {
        "authenticated": False,
        "user": None,
        "access_token": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# ==========================================
# API COMMUNICATION
# ==========================================

def headers():

    result = {
        "Accept": "application/json"
    }

    user = st.session_state.get("user") or {}

    user_id = user.get("id") or user.get("user_id")

    if user_id:
        result["X-User-ID"] = str(user_id)

    token = st.session_state.get("access_token")

    if token:
        result["Authorization"] = f"Bearer {token}"

    return result


def api_request(
    method,
    path,
    json=None,
    data=None,
    files=None,
    timeout=TIMEOUT
):

    try:

        response = requests.request(
            method,
            f"{API_BASE}{path}",
            headers=headers(),
            json=json,
            data=data,
            files=files,
            timeout=timeout
        )

        if response.status_code >= 400:

            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text

            raise RuntimeError(
                f"{response.status_code}: {detail}"
            )

        if not response.content:
            return {}

        content_type = response.headers.get(
            "content-type", ""
        )

        if "json" in content_type:
            return response.json()

        return response.content

    except requests.exceptions.ConnectionError:

        raise RuntimeError(
            "Cannot connect to ORTHO-AI backend. "
            "Please start FastAPI."
        )

    except requests.exceptions.Timeout:

        raise RuntimeError(
            "Backend response timed out. Please try again."
        )


def get_value(data, *keys, default="—"):

    for key in keys:

        if isinstance(data, dict) and data.get(key) is not None:
            return data[key]

    return default


# ==========================================
# COMMON COMPONENTS
# ==========================================

def show_error(error):
    st.error(str(error))


def gradcam_colour_legend():
    """Display the meaning of the three Grad-CAM attention colours."""
    st.markdown("#### Grad-CAM Colour Legend")
    st.markdown(
        """
        <div style="display:flex;flex-wrap:wrap;gap:14px;padding:14px 16px;"
        "background:#ffffff;border:1px solid #d7e7f2;border-radius:12px;"
        "margin:8px 0 12px 0;">
          <div style="display:flex;align-items:center;gap:8px;min-width:180px;">
            <span style="width:20px;height:20px;border-radius:5px;"
            "background:#ff3030;display:inline-block;border:1px solid #b91c1c;"></span>
            <span style="color:#142746;font-weight:700;">Red – High attention</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;min-width:180px;">
            <span style="width:20px;height:20px;border-radius:5px;"
            "background:#ffcc33;display:inline-block;border:1px solid #c28a00;"></span>
            <span style="color:#142746;font-weight:700;">Yellow – Medium attention</span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;min-width:180px;">
            <span style="width:20px;height:20px;border-radius:5px;"
            "background:#90ee90;display:inline-block;border:1px solid #399b52;"></span>
            <span style="color:#142746;font-weight:700;">Light green – Low attention</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption(
        "These colours show relative CNN attention, not confirmed normal or abnormal tissue. "
        "The highlighted regions are model explanations and must be reviewed by a qualified doctor."
    )


def hero():

    st.markdown("""
    <div class="hero">
        <div style="color:#8ff3e4;font-weight:800;letter-spacing:2px">
            AI-ASSISTED SPINAL X-RAY ASSESSMENT
        </div>
        <h1>ORTHO-AI</h1>
        <p>
            Biomechanical Features of Orthopaedic Patients
            Using Machine Learning
        </p>
    </div>
    """, unsafe_allow_html=True)


def page_header(title, description):

    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<p>{description}</p>',
        unsafe_allow_html=True
    )


# ==========================================
# LOGIN PAGE
# ==========================================

def login():

    left, right = st.columns([1.12, .88], gap="large")

    with left:

        st.markdown("""
        <div class="hero-panel">
            <div style="color:#8ff3e4;font-weight:800">
                SMARTER SPINAL X-RAY REVIEW
            </div>
            <h2>AI-assisted<br>Spine Analysis</h2>
            <p>
                An explainable image-analysis platform designed
                to support orthopaedic review through CNN-based
                assessment, Grad-CAM visualisation and clinical workflows.
            </p>
            <br>
            🩻 X-ray Analysis &nbsp; 🧠 CNN Prediction
            <br><br>
            ✨ Grad-CAM &nbsp; 📄 Digital Reports
            <br><br>
            🔐 Role-based Access
        </div>
        """, unsafe_allow_html=True)

        a, b, c = st.columns(3)

        for col, icon, title in [
            (a, "🩻", "Image Analysis"),
            (b, "🔎", "Explainable AI"),
            (c, "🔐", "Secure Portals")
        ]:

            with col:

                st.markdown(
                    f"""
                    <div class="feature-tile">
                        <h2>{icon}</h2>
                        <b>{title}</b>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    with right:

        st.markdown(
            '<div class="login-panel">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<h3 style="text-align:center;color:#102b55">'
            'Welcome to ORTHO-AI</h3>',
            unsafe_allow_html=True
        )

        st.caption("Sign in with your registered account")

        role = st.radio(
            "Account type",
            ["Technician", "Doctor", "Patient"],
            horizontal=True
        )

        with st.form("login_form"):

            username = st.text_input(
                "Username or email",
                placeholder="Enter your username"
            )

            password = st.text_input(
                "Password",
                type="password"
            )

            submit = st.form_submit_button(
                "Secure Login →",
                use_container_width=True
            )

        if submit:

            if not username.strip() or not password:

                st.warning("Enter username and password.")

            else:

                try:

                    result = api_request(
                        "POST",
                        "/login",
                        json={
                            "username": username.strip(),
                            "password": password,
                            "role": role
                        }
                    )

                    if not result.get("success"):
                        raise RuntimeError(
                            result.get("message", "Login failed.")
                        )

                    user_data = result.get("user", result)

                    returned_role = str(
                        user_data.get("role", "")
                    ).title()

                    if returned_role != role:
                        raise RuntimeError(
                            "Selected account type does not match your account."
                        )

                    st.session_state.user = {
                        "id": user_data.get("id"),
                        "user_id": user_data.get("user_id"),
                        "name": user_data.get("name"),
                        "username": user_data.get("username"),
                        "email": user_data.get("email"),
                        "role": returned_role,
                        "patient_id": user_data.get("patient_id")
                    }

                    st.session_state.access_token = (
                        result.get("access_token")
                        or result.get("token")
                    )

                    st.session_state.authenticated = True

                    st.rerun()

                except Exception as error:

                    show_error(error)

        st.markdown("</div>", unsafe_allow_html=True)

        st.caption(f"Backend: {API_BASE}")

    st.caption(
        "Academic decision-support prototype. "
        "AI output must be reviewed by a qualified doctor."
    )


# ==========================================
# TECHNICIAN DASHBOARD
# ==========================================

def technician():

    page_header(
        "Technician Workspace",
        "Register patients, manage records and upload spinal X-rays."
    )

    try:

        response = api_request("GET", "/patients")

        patients = response.get("patients", [])

    except Exception as error:

        patients = []

        st.warning(f"Could not load patient directory: {error}")

    tab1, tab2, tab3 = st.tabs([
        "＋ Register Patient",
        "⬆ Upload X-ray",
        "Patients"
    ])

    # --------------------------------------
    # REGISTER PATIENT
    # --------------------------------------

    with tab1:

        st.subheader("Register a New Patient")

        with st.form(
            "patient_registration",
            clear_on_submit=True
        ):

            a, b = st.columns(2)

            with a:

                full_name = st.text_input(
                    "Full Name *"
                )

                username = st.text_input(
                    "Patient Username *",
                    placeholder="Example: patient02"
                )

                email = st.text_input(
                    "Email Address *"
                )

                age = st.number_input(
                    "Age",
                    min_value=1,
                    max_value=120,
                    value=25
                )

            with b:

                password = st.text_input(
                    "Initial Password *",
                    type="password",
                    help="At least 8 characters. Share it securely with the patient."
                )

                gender = st.selectbox(
                    "Gender",
                    [
                        "Prefer not to say",
                        "Female",
                        "Male",
                        "Other"
                    ]
                )

                phone = st.text_input(
                    "Phone Number"
                )

            notes = st.text_area(
                "Referral / Relevant Notes"
            )

            save = st.form_submit_button(
                "Register Patient",
                type="primary",
                use_container_width=True
            )

        if save:

            if not all([
                full_name.strip(),
                username.strip(),
                email.strip(),
                password
            ]):

                st.error(
                    "Please fill in all required fields."
                )

            elif len(password) < 8:

                st.error(
                    "Password must contain at least 8 characters."
                )

            else:

                try:

                    result = api_request(
                        "POST",
                        "/patients",
                        json={
                            "full_name": full_name.strip(),
                            "username": username.strip(),
                            "email": email.strip(),
                            "password": password,
                            "age": int(age),
                            "gender": gender,
                            "phone": phone.strip(),
                            "notes": notes.strip()
                        }
                    )

                    patient_data = result.get("patient", {})

                    st.success(
                        "Patient registered successfully!"
                    )

                    st.write(
                        f"**Patient ID:** {patient_data.get('patient_id')}"
                    )

                    st.write(
                        f"**Username:** {patient_data.get('username')}"
                    )

                    st.info(
                        "The patient account and profile have been saved."
                    )

                    st.rerun()

                except Exception as error:

                    show_error(error)

    # --------------------------------------
    # UPLOAD / CAPTURE X-RAY
    # --------------------------------------

    with tab2:

        st.subheader("Upload or Capture Spinal X-ray")
        st.caption("Choose an existing image or capture an X-ray using your laptop camera.")

        if not patients:
            st.info("No patient records found. Register a patient first.")
        else:
            options = {}
            for patient in patients:
                patient_id = patient.get("patient_id")
                name = patient.get("name", "Patient")
                if patient_id is not None:
                    options[f"{name} · Patient ID {patient_id}"] = patient_id

            if options:
                selected = st.selectbox(
                    "Select Patient",
                    list(options.keys()),
                    key="xray_patient_select"
                )

                source_choice = st.radio(
                    "Choose X-ray input method",
                    ["Upload from computer", "Capture using camera"],
                    horizontal=True,
                    key="xray_source_choice"
                )

                image_file = None
                if source_choice == "Upload from computer":
                    image_file = st.file_uploader(
                        "Choose spinal X-ray image",
                        type=["png", "jpg", "jpeg"],
                        key="xray_file_upload"
                    )
                else:
                    image_file = st.camera_input(
                        "Position the X-ray in front of your camera and capture it",
                        key="xray_camera_capture"
                    )

                if image_file is not None:
                    try:
                        image_bytes = image_file.getvalue()
                        preview = Image.open(__import__("io").BytesIO(image_bytes)).convert("RGB")
                        preview.verify() if False else None
                        st.image(
                            image_bytes,
                            caption=getattr(image_file, "name", None) or "Captured X-ray",
                            width=500
                        )

                        st.caption("Image quality will be checked before AI analysis.")

                        if st.button(
                            "Submit X-ray for AI Analysis",
                            type="primary",
                            use_container_width=True,
                            key="submit_xray_analysis"
                        ):
                            try:
                                # Laplacian variance is a basic blur-screening
                                # heuristic; threshold should be calibrated on project images.
                                import cv2
                                import numpy as np

                                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                                decoded = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                                if decoded is None:
                                    st.error("This image could not be read. Please upload or capture it again.")
                                    st.stop()

                                gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
                                blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                                st.caption(f"Image sharpness score: {blur_score:.1f}")

                                # Initial conservative demo threshold. Validate against
                                # representative clear and blurred X-rays before deployment.
                                if blur_score < 60.0:
                                    st.error(
                                        "Image appears blurred or unclear. Please upload or capture a sharper X-ray image. "
                                        "AI analysis was not started."
                                    )
                                    st.stop()

                                st.success("Image quality check passed. Starting AI analysis...")
                                filename = getattr(image_file, "name", None) or "captured_xray.jpg"
                                mime_type = getattr(image_file, "type", None) or "image/jpeg"

                                result = api_request(
                                    "POST",
                                    "/upload-xray",
                                    data={"patient_id": str(options[selected])},
                                    files={"file": (filename, image_bytes, mime_type)}
                                )

                                st.success("X-ray analysis completed.")
                                st.subheader("CNN Prediction")
                                st.metric("Predicted Class", result.get("predicted_class", "—"))

                                confidence = result.get("confidence")
                                if confidence is not None:
                                    st.metric(
                                        "Model Confidence",
                                        f"{float(confidence) * 100:.2f}%" if float(confidence) <= 1
                                        else f"{float(confidence):.2f}%"
                                    )

                                st.subheader("Class Probabilities")
                                st.json(result.get("probabilities", {}))
                                st.subheader("Grad-CAM Explainability")

                                heatmap_url = result.get("heatmap_url")
                                heatmap_path = result.get("heatmap_path")
                                if not heatmap_url and heatmap_path:
                                    heatmap_filename = Path(heatmap_path).name
                                    heatmap_url = f"/gradcam/{heatmap_filename}"

                                if heatmap_url:
                                    if not str(heatmap_url).startswith("/"):
                                        heatmap_url = "/" + str(heatmap_url)
                                    try:
                                        heatmap_response = requests.get(
                                            f"{API_BASE}{heatmap_url}",
                                            headers=headers(),
                                            timeout=TIMEOUT
                                        )
                                        heatmap_response.raise_for_status()
                                        st.image(
                                            heatmap_response.content,
                                            caption="Grad-CAM: regions that influenced the CNN prediction",
                                            use_container_width=True
                                        )
                                        gradcam_colour_legend()
                                        st.caption(
                                            "The heatmap visualises model attention. "
                                            "It does not independently identify or confirm a medical abnormality."
                                        )
                                    except requests.RequestException as image_error:
                                        st.warning(
                                            "Prediction completed, but the Grad-CAM image "
                                            f"could not be loaded: {image_error}"
                                        )
                                else:
                                    st.warning("The backend did not return a Grad-CAM image path.")

                                st.write("Doctor report status:", result.get("report_status", "Pending"))

                            except ImportError:
                                st.error(
                                    "OpenCV or NumPy is not installed. In your activated virtual environment run: "
                                    "pip install opencv-python-headless numpy"
                                )
                            except Exception as error:
                                show_error(error)

                    except Exception as error:
                        st.error(f"Invalid image file: {error}")

    # --------------------------------------
    # PATIENT DIRECTORY
    # --------------------------------------

    with tab3:

        st.subheader("Patient Directory")

        search = st.text_input(
            "Search by patient name, username or ID"
        )

        filtered = [
            patient for patient in patients
            if search.lower() in str(patient).lower()
        ]

        if filtered:

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No matching patients found.")


# ==========================================
# DOCTOR DASHBOARD
# ==========================================

def doctor():

    page_header(
        "Clinical Review",
        "Review submitted X-rays, AI predictions and doctor reports."
    )

    try:
        response = api_request("GET", "/doctor/pending-reports")
        pending = response if isinstance(response, list) else response.get("reports", [])
    except Exception as error:
        st.error(f"Could not load reports: {error}")
        pending = []

    st.metric("Cases Awaiting Review", len(pending))

    if not pending:
        st.info("No pending reports assigned to your account.")
        return

    labels = {}
    for item in pending:
        report_id = item.get("report_id", item.get("id"))
        patient_name = item.get("patient_name") or "Patient details unavailable"
        labels[f"Report {report_id} · {patient_name}"] = item

    selected = st.selectbox("Select Report", list(labels.keys()))
    case = labels[selected]
    report_id = case.get("report_id", case.get("id"))

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Patient Information")
        st.write(f"**Patient:** {case.get('patient_name') or 'Not available'}")
        st.write(f"**Patient ID:** {case.get('patient_id', '—')}")
        st.write(f"**Age:** {case.get('patient_age', '—')}")
        st.write(f"**Gender:** {case.get('patient_gender', '—')}")
        st.write(f"**Report ID:** {report_id}")
        st.markdown("#### Original X-ray")
        try:
            original_bytes = api_request("GET", f"/doctor/report/{report_id}/xray")
            st.image(original_bytes, caption="Original uploaded X-ray", use_container_width=True)
        except Exception as error:
            st.warning(f"Original X-ray could not be displayed: {error}")

    with right:
        st.subheader("AI Assessment")
        st.write(f"**Prediction:** {case.get('predicted_class') or 'Not available'}")
        confidence = case.get("confidence")
        if confidence is not None:
            value = float(confidence)
            st.metric("Model Confidence", f"{value * 100:.2f}%" if value <= 1 else f"{value:.2f}%")
        st.markdown("#### Grad-CAM Explainability")
        try:
            gradcam_bytes = api_request("GET", f"/doctor/report/{report_id}/gradcam")
            st.image(gradcam_bytes, caption="Grad-CAM attention overlay", use_container_width=True)
            gradcam_colour_legend()
        except Exception as error:
            st.warning(f"Grad-CAM image could not be displayed: {error}")
        st.caption("Grad-CAM indicates image regions that influenced the model; it is not a diagnosis.")

    st.subheader("Doctor's Decision")
    notes = st.text_area("Clinical Notes", key=f"doctor_notes_{report_id}")
    a, b = st.columns(2)

    if a.button("✓ Approve Report", type="primary", use_container_width=True):
        try:
            api_request("POST", f"/doctor/approve/{report_id}", json={"doctor_notes": notes})
            st.success("Report approved.")
            st.rerun()
        except Exception as error:
            show_error(error)

    if b.button("✕ Reject Report", use_container_width=True):
        try:
            api_request("POST", f"/doctor/reject/{report_id}", json={"doctor_notes": notes})
            st.warning("Report rejected.")
            st.rerun()
        except Exception as error:
            show_error(error)


# ==========================================
# PATIENT DASHBOARD
# ==========================================

def patient():
    """Read-only patient portal. The API returns only this account's approved reports."""
    user = st.session_state.user or {}
    user_id = user.get("id") or user.get("user_id")
    if not user_id:
        st.error("Patient account could not be identified. Please log in again.")
        return

    st.markdown("""
    <div class="patient-welcome">
      <div class="patient-eyebrow">PERSONAL HEALTHSPACE</div>
      <div class="patient-heading">My ORTHO-AI Portal</div>
      <div class="patient-subtitle">Your profile and doctor-released reports, in one private place.</div>
    </div>
    """, unsafe_allow_html=True)

    try:
        profile = api_request("GET", f"/patients/{user_id}")
    except Exception as error:
        st.error(f"Your profile could not be loaded: {error}")
        return

    # Profile values are retrieved for the currently logged-in account only.
    st.markdown("### My profile")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Patient", get_value(profile, "name", default=user.get("name", "—")))
    p2.metric("Patient ID", get_value(profile, "patient_id"))
    p3.metric("Age", get_value(profile, "age"))
    p4.metric("Gender", get_value(profile, "gender"))
    if profile.get("phone"):
        st.caption(f"Contact number: {profile.get('phone')}")

    st.divider()
    st.markdown("### My approved medical reports")
    st.caption("Only reports approved by your doctor are shown here. This portal is read-only.")

    try:
        response = api_request("GET", f"/patients/{user_id}/reports")
        reports = response.get("reports", [])
    except Exception as error:
        st.error(f"Your report history could not be loaded: {error}")
        return

    # Defensive frontend filter; the backend also enforces patient ownership and Approved status.
    reports = [r for r in reports if str(r.get("status", "Approved")).lower() == "approved"]
    if not reports:
        st.info("No approved reports are available yet. Your report will appear here after your doctor approves it.")
        st.markdown("<div class='patient-empty'>Your medical reports will appear here once they have been reviewed and released by your doctor.</div>", unsafe_allow_html=True)
        return

    st.success(f"{len(reports)} approved report(s) available in your account.")
    report_labels = {}
    for item in reports:
        rid = item.get("report_id")
        date_text = item.get("upload_date") or "Date unavailable"
        prediction = item.get("predicted_class") or "AI assessment"
        report_labels[f"Report #{rid}  ·  {prediction}  ·  {date_text}"] = item

    selected_label = st.selectbox("Choose a report to view", list(report_labels.keys()))
    report = report_labels[selected_label]
    report_id = int(report["report_id"])

    st.markdown("<div class='patient-report-banner'><b>Doctor-approved report</b><span>Private to your patient account</span></div>", unsafe_allow_html=True)
    st.markdown("#### AI assessment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", report.get("predicted_class") or "—")
    raw_confidence = report.get("confidence")
    if raw_confidence is None:
        c2.metric("Model confidence", "—")
    else:
        confidence = float(raw_confidence)
        c2.metric("Model confidence", f"{confidence * 100:.2f}%" if confidence <= 1 else f"{confidence:.2f}%")
    c3.metric("Report status", "Approved")

    st.markdown("#### X-ray and explainability")
    original_col, heatmap_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("**Original X-ray**")
        try:
            original = api_request("GET", f"/patients/{user_id}/reports/{report_id}/xray")
            st.image(original, use_container_width=True)
        except Exception as error:
            st.warning(f"Original X-ray is unavailable: {error}")
    with heatmap_col:
        st.markdown("**Grad-CAM visualisation**")
        try:
            heatmap = api_request("GET", f"/patients/{user_id}/reports/{report_id}/gradcam")
            st.image(heatmap, use_container_width=True)
            gradcam_colour_legend()
        except Exception as error:
            st.warning(f"Grad-CAM image is unavailable: {error}")

    st.caption("Grad-CAM highlights image regions that influenced the CNN prediction. It does not independently identify or confirm a medical abnormality.")
    st.markdown("#### Doctor's review")
    notes = report.get("doctor_notes") or "No additional clinical notes were provided."
    st.info(notes)

    try:
        pdf_data = api_request("GET", f"/patients/{user_id}/reports/{report_id}/pdf")
        st.download_button(
            "Download my approved PDF report",
            data=pdf_data,
            file_name=f"ORTHO_AI_Report_{report_id}.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
            key=f"patient_pdf_{report_id}",
        )
    except Exception as error:
        st.warning(f"PDF report is not available: {error}")

    st.caption("Privacy: You can view and download only reports linked to your own patient account. You cannot edit records or access another patient's information.")

# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    if not st.session_state.authenticated:

        login()

        return

    user = st.session_state.user or {}

    role = user.get("role")

    if role not in [
        "Technician",
        "Doctor",
        "Patient"
    ]:

        st.session_state.authenticated = False

        st.session_state.user = None

        st.error("Unrecognised account role.")

        st.rerun()

    top1, top2 = st.columns([.8, .2])

    with top1:

        st.write(
            f"**{user.get('name', 'User')}** · {role} Portal"
        )

    with top2:

        if st.button("Log out"):

            st.session_state.authenticated = False

            st.session_state.user = None

            st.session_state.access_token = None

            st.rerun()

    with st.sidebar:

        st.title("🦴 ORTHO-AI")

        st.caption("SPINAL X-RAY WORKSPACE")

        st.divider()

        st.write(user.get("name"))

        st.write(f"{role} Portal")

        st.caption(f"API: {API_BASE}")

    hero()

    if role == "Technician":

        technician()

    elif role == "Doctor":

        doctor()

    else:

        patient()

    st.divider()

    st.caption(
        "ORTHO-AI is an academic decision-support prototype. "
        "AI predictions and Grad-CAM visualisations do not "
        "establish a diagnosis. Clinical decisions require "
        "qualified doctor review."
    )


if __name__ == "__main__":

    main()
