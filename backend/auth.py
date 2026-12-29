
import hashlib
import secrets
import re

from sqlalchemy import text
from backend.database import SessionLocal


# Secure password hashing
def hash_password(password):
    salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        600000
    ).hex()

    return f"{salt}${password_hash}"


# Verify password
def verify_password(password, stored_hash):
    try:
        salt, original_hash = stored_hash.split("$")

        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            600000
        ).hex()

        return secrets.compare_digest(new_hash, original_hash)

    except (ValueError, AttributeError):
        return False


# Generate a unique username from the person's name
def generate_username(db, name):
    base = re.sub(r"[^a-zA-Z0-9]", "", name.lower())

    if not base:
        base = "patient"

    username = base
    counter = 1

    while db.execute(
        text("SELECT id FROM users WHERE username = :username"),
        {"username": username}
    ).first():
        username = f"{base}{counter}"
        counter += 1

    return username


# Register a patient
def register_user(name, email, password, role="Patient", username=None):

    if role != "Patient":
        return False, "Staff accounts must be created by an administrator."

    if not name.strip() or not email.strip() or len(password) < 8:
        return False, "Enter valid details. Password must be at least 8 characters."

    db = SessionLocal()

    try:
        if not username or not username.strip():
            username = generate_username(db, name)
        else:
            username = username.strip().lower()

        existing = db.execute(
            text("""
                SELECT id FROM users
                WHERE username = :username OR email = :email
            """),
            {
                "username": username,
                "email": email.strip().lower()
            }
        ).first()

        if existing:
            return False, "Username or email is already registered."

        password_hash = hash_password(password)

        db.execute(
            text("""
                INSERT INTO users
                (name, username, email, password_hash, role)
                VALUES
                (:name, :username, :email, :password_hash, :role)
            """),
            {
                "name": name.strip(),
                "username": username,
                "email": email.strip().lower(),
                "password_hash": password_hash,
                "role": role
            }
        )

        db.commit()

        return True, f"Registration successful! Your username is {username}."

    except Exception:
        db.rollback()
        return False, "Registration failed. Please check the details."

    finally:
        db.close()


# Login using username or email
def login_user(username, password, expected_role=None):

    db = SessionLocal()

    try:
        identifier = username.strip().lower()

        user = db.execute(
            text("""
                SELECT id, name, username, email, password_hash, role
                FROM users
                WHERE LOWER(username) = :identifier
                   OR LOWER(email) = :identifier
                LIMIT 1
            """),
            {"identifier": identifier}
        ).mappings().first()

        if not user or not verify_password(password, user["password_hash"]):
            return {
                "success": False,
                "message": "Invalid username or password."
            }

        if expected_role and user["role"].lower() != expected_role.lower():
            return {
                "success": False,
                "message": "The selected account type does not match this account."
            }

        user_data = {
            "id": user["id"],
            "user_id": user["id"],
            "name": user["name"],
            "username": user["username"],
            "email": user["email"],
            "role": user["role"]
        }

        return {
            "success": True,
            "message": "Login successful!",
            **user_data,
            "user": user_data
        }

    finally:
        db.close()
