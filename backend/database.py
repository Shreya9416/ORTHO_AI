
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import sessionmaker, declarative_base

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = int(os.getenv("DB_PORT", "4000"))
DB_NAME = os.getenv("DB_NAME", "ortho_ai")

CA_PATH = BASE_DIR / "ca.pem"

if not DB_USER or not DB_PASSWORD or not DB_HOST:
    raise ValueError("TiDB database credentials are missing in .env")

if not CA_PATH.exists():
    raise FileNotFoundError("ca.pem not found in project root")

DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)

engine = create_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    connect_args={
        "ssl": {"ca": str(CA_PATH)}
    }
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def test_connection():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        print("TiDB Cloud connection successful!")
        print(f"Connected to database: {DB_NAME}")
        return True

    except Exception as error:
        print("Database connection failed:", error)
        return False


if __name__ == "__main__":
    test_connection()
