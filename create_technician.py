
from sqlalchemy import text

from backend.database import SessionLocal
from backend.auth import hash_password

# Technician details
name = input("Technician name: ").strip()
email = input("Technician email: ").strip().lower()
password = input("Set technician password: ")

# Validate details
if not name or not email or len(password) < 8:
    print("Enter valid details. Password must be at least 8 characters.")
    raise SystemExit

db = SessionLocal()

try:
    # Check whether email already exists
    existing = db.execute(
        text("SELECT id FROM users WHERE email = :email"),
        {"email": email}
    ).first()

    if existing:
        print("This email is already registered. No account created.")

    else:
        # Create Technician account
        db.execute(
            text("""
                INSERT INTO users
                (name, email, password_hash, role)
                VALUES
                (:name, :email, :password_hash, 'Technician')
            """),
            {
                "name": name,
                "email": email,
                "password_hash": hash_password(password)
            }
        )

        db.commit()

        print("\nTechnician account created successfully!")

except Exception as error:
    db.rollback()
    print("Account creation failed:", error)

finally:
    db.close()
