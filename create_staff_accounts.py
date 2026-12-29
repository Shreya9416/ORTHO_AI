
from sqlalchemy import text
from backend.database import SessionLocal
from backend.auth import hash_password

accounts = [
    ("Technician User", "technician", "technician@ortho-ai.local", "tech12345", "Technician"),
    ("Doctor User", "testdoctor", "doctor@ortho-ai.local", "doctor12345", "Doctor"),
]

db = SessionLocal()

try:
    for name, username, email, password, role in accounts:
        existing = db.execute(
            text("SELECT id FROM users WHERE username = :username"),
            {"username": username}
        ).first()

        if existing:
            db.execute(
                text("""
                    UPDATE users
                    SET password_hash = :password_hash, role = :role
                    WHERE username = :username
                """),
                {
                    "password_hash": hash_password(password),
                    "role": role,
                    "username": username
                }
            )
            print(f"Updated: {username}")
        else:
            db.execute(
                text("""
                    INSERT INTO users
                    (name, username, email, password_hash, role)
                    VALUES
                    (:name, :username, :email, :password_hash, :role)
                """),
                {
                    "name": name,
                    "username": username,
                    "email": email,
                    "password_hash": hash_password(password),
                    "role": role
                }
            )
            print(f"Created: {username}")

    db.commit()
    print("\nStaff accounts created successfully!")

except Exception as e:
    db.rollback()
    print("Error:", e)

finally:
    db.close()
