
from sqlalchemy import text

from backend.database import SessionLocal
from backend.auth import hash_password


# ==========================================
# REGISTER A NEW PATIENT
# ==========================================

def create_patient(
    name,
    username,
    email,
    password,
    age,
    gender,
    phone
):
    """Create a patient account and profile together."""

    if not name or not name.strip():
        return False, "Patient name is required."

    if not username or not username.strip():
        return False, "Username is required."

    if not email or not email.strip():
        return False, "Email address is required."

    if not password or len(password) < 8:
        return False, "Password must contain at least 8 characters."

    if not isinstance(age, int) or not 1 <= age <= 120:
        return False, "Enter a valid patient age."

    if gender not in ["Female", "Male", "Other", "Prefer not to say"]:
        return False, "Invalid gender selection."

    db = SessionLocal()

    try:
        username = username.strip().lower()
        email = email.strip().lower()

        # Check whether username or email already exists
        existing = db.execute(
            text("""
                SELECT id
                FROM users
                WHERE username = :username
                   OR email = :email
            """),
            {
                "username": username,
                "email": email
            }
        ).first()

        if existing:
            return False, "Username or email is already registered."

        password_hash = hash_password(password)

        # Create patient user account
        user_result = db.execute(
            text("""
                INSERT INTO users
                (name, username, email, password_hash, role)
                VALUES
                (:name, :username, :email, :password_hash, 'Patient')
            """),
            {
                "name": name.strip(),
                "username": username,
                "email": email,
                "password_hash": password_hash
            }
        )

        user_id = user_result.lastrowid

        # Create patient profile
        patient_result = db.execute(
            text("""
                INSERT INTO patients
                (user_id, age, gender, phone)
                VALUES
                (:user_id, :age, :gender, :phone)
            """),
            {
                "user_id": user_id,
                "age": age,
                "gender": gender,
                "phone": phone.strip() if phone else ""
            }
        )

        patient_id = patient_result.lastrowid

        # Commit both records together
        db.commit()

        return True, {
            "user_id": user_id,
            "patient_id": patient_id,
            "name": name.strip(),
            "username": username,
            "email": email,
            "role": "Patient",
            "message": "Patient registered successfully."
        }

    except Exception as error:
        db.rollback()
        return False, str(error)

    finally:
        db.close()


# ==========================================
# ADD PATIENT PROFILE TO EXISTING ACCOUNT
# ==========================================

def add_patient(user_id, age, gender, phone):

    db = SessionLocal()

    try:
        query = text("""
            INSERT INTO patients
            (user_id, age, gender, phone)
            VALUES
            (:user_id, :age, :gender, :phone)
        """)

        result = db.execute(query, {
            "user_id": user_id,
            "age": age,
            "gender": gender,
            "phone": phone
        })

        db.commit()

        return True, result.lastrowid

    except Exception as error:
        db.rollback()
        return False, str(error)

    finally:
        db.close()


# ==========================================
# GET PATIENT PROFILE
# ==========================================

def get_patient(user_id):

    db = SessionLocal()

    try:
        query = text("""
            SELECT
                p.id AS patient_id,
                p.user_id,
                u.name,
                u.username,
                u.email,
                p.age,
                p.gender,
                p.phone
            FROM patients p
            JOIN users u ON p.user_id = u.id
            WHERE p.user_id = :user_id
        """)

        patient = db.execute(
            query,
            {"user_id": user_id}
        ).mappings().first()

        return dict(patient) if patient else None

    finally:
        db.close()


# ==========================================
# GET ALL PATIENTS
# ==========================================

def get_all_patients():

    db = SessionLocal()

    try:
        query = text("""
            SELECT
                p.id AS patient_id,
                p.user_id,
                u.name,
                u.username,
                u.email,
                p.age,
                p.gender,
                p.phone
            FROM patients p
            JOIN users u ON p.user_id = u.id
            ORDER BY p.id DESC
        """)

        patients = db.execute(query).mappings().all()

        return [dict(patient) for patient in patients]

    finally:
        db.close()


# ==========================================
# UPDATE PATIENT PROFILE
# ==========================================

def update_patient(user_id, age, gender, phone):

    db = SessionLocal()

    try:
        query = text("""
            UPDATE patients
            SET age = :age,
                gender = :gender,
                phone = :phone
            WHERE user_id = :user_id
        """)

        result = db.execute(query, {
            "user_id": user_id,
            "age": age,
            "gender": gender,
            "phone": phone
        })

        db.commit()

        return result.rowcount > 0

    except Exception:
        db.rollback()
        return False

    finally:
        db.close()
