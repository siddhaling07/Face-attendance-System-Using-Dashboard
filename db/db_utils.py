# db/db_utils.py
import os
import mysql.connector
from mysql.connector import Error
from dotenv import load_dotenv
from datetime import datetime, timedelta

# Load .env if present (project_root/.env)
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
dotenv_path = os.path.join(proj_root, ".env")
load_dotenv(dotenv_path)

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 3306) or 3306),
    "database": os.getenv("DB_NAME", "face_attendance"),
    "user": os.getenv("DB_USER", "attendance_app"),
    "password": os.getenv("DB_PASS", "") or None,
    # optional: timeout
    "connection_timeout": int(os.getenv("DB_TIMEOUT", 10) or 10)
}

def get_connection():
    """
    Return a new mysql.connector connection using DB_CONFIG.
    Caller is responsible for closing the connection.
    """
    try:
        # If password is None, mysql-connector will try auth methods;
        # if connection fails, exception will bubble up.
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        print("get_connection error:", e)
        raise

def ensure_user_exists(user_id, name=None):
    """
    Ensure a user row exists in users table. Returns True on success.
    """
    conn = None
    cur = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM users WHERE user_id = %s LIMIT 1", (user_id,))
        if cur.fetchone():
            cur.close()
            conn.close()
            return True

        if name is None:
            name = str(user_id)
        cur.execute("INSERT INTO users (user_id, name) VALUES (%s, %s)", (user_id, name))
        conn.commit()
        cur.close()
        conn.close()
        print(f"[DB] Created missing user {user_id} (name={name})")
        return True
    except Exception as e:
        print("ensure_user_exists error:", e)
        try:
            if cur: cur.close()
            if conn: conn.close()
        except:
            pass
        return False

def insert_attendance(user_id, name, confidence=None, status='PRESENT', source='webcam'):
    """
    Insert an attendance row. Ensures the user exists first.
    Returns True on success, False on error.
    """
    conn = None
    cur = None
    try:
        ok_user = ensure_user_exists(user_id, name)
        if not ok_user:
            print("[DB] ensure_user_exists failed, aborting insert")
            return False

        conn = get_connection()
        cur = conn.cursor()
        q = """INSERT INTO attendance (user_id, name, `timestamp`, status, source, confidence)
               VALUES (%s, %s, NOW(), %s, %s, %s)"""
        cur.execute(q, (user_id, name, status, source, confidence))
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print("DB insert error:", e)
        try:
            if cur: cur.close()
            if conn:
                try:
                    conn.rollback()
                except:
                    pass
                conn.close()
        except:
            pass
        return False

def get_last_attendance(user_id):
    """
    Return the timestamp (datetime) of the last attendance for user_id or None.
    """
    conn = None
    cur = None
    try:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT `timestamp` FROM attendance WHERE user_id = %s ORDER BY `timestamp` DESC LIMIT 1", (user_id,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if row:
            # row[0] is a datetime object from mysql-connector
            return row[0]
        return None
    except Exception as e:
        print("get_last_attendance error:", e)
        try:
            if cur: cur.close()
            if conn: conn.close()
        except:
            pass
        return None
