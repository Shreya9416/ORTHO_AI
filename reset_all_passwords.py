
from sqlalchemy import text
from backend.database import SessionLocal
from backend.auth import hash_password

# Existing accounts and their new passwords
accounts = [
    ("technician", "Technician", "tech12345"),
    ("testdoctor", "Doctor", "doctor12345"),
    ("testpatient", "Patient", "patient12345"),
]

db = SessionLocal()

try:
    # First verify that all three accounts exist
    for username, role, password in accounts:

        user = db.execute(
            text("""
                SELECT id
                FROM users
                WHERE username = :username
                AND LOWER(role) = LOWER(:role)
            """),
            {
                "username": username,
                "role": role
            }
        ).first()

        if not user:
            raise Exception(
                f"Account not found: {username} ({role})."
            )

    # Update passwords using secure hashing
    for username, role, password in accounts:

        db.execute(
            text("""
                UPDATE users
                SET password_hash = :password_hash
                WHERE username = :username
                AND LOWER(role) = LOWER(:role)
            """),
            {
                "password_hash": hash_password(password),
                "username": username,
                "role": role
            }
        )

    db.commit()

    print("\n================================")
    print(" ORTHO-AI PASSWORD RESET SUCCESS")
    print("================================")
    print("Technician: technician")
    print("Doctor:     testdoctor")
    print("Patient:    testpatient")
    print("\nAll three passwords updated!")

except Exception as error:

    db.rollback()
    print("\nPassword reset failed:", error)

finally:
    db.close()

