# debug_db.py
from dotenv import load_dotenv
import os

print("Loading .env from project root...")
load_dotenv(".env")

print("\nENVIRONMENT VARIABLES:")
print("DB_USER =", repr(os.getenv("DB_USER")))
print("DB_PASS =", repr(os.getenv("DB_PASS")))
print("DB_NAME =", repr(os.getenv("DB_NAME")))
print("DB_HOST =", repr(os.getenv("DB_HOST")))
print("DB_PORT =", repr(os.getenv("DB_PORT")))

print("\nAttempting MySQL Connection...")
import mysql.connector

cfg = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 3306)),
    "database": os.getenv("DB_NAME", "face_attendance"),
    "user": os.getenv("DB_USER", "attendance_app"),
    "password": os.getenv("DB_PASS", "")
}

try:
    conn = mysql.connector.connect(**cfg)
    print("Connected OK:", conn.is_connected())
    conn.close()
except Exception as e:
    print("Connection FAILED:", repr(e))
