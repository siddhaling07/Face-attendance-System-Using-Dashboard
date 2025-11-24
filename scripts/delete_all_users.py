# scripts/delete_all_users.py

import os, sys

# --- FIX: make sure project root is importable ---
proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)
# -------------------------------------------------

from db.db_utils import get_connection


def delete_all_users():
    conn = get_connection()
    try:
        cur = conn.cursor()

        print("Deleting all attendance records...")
        cur.execute("DELETE FROM attendance;")

        print("Deleting all users...")
        cur.execute("DELETE FROM users;")

        print("Resetting auto-increment counters...")
        cur.execute("ALTER TABLE users AUTO_INCREMENT = 1;")
        cur.execute("ALTER TABLE attendance AUTO_INCREMENT = 1;")

        conn.commit()
        print("\nSUCCESS: All users and related attendance records deleted.")

    except Exception as e:
        conn.rollback()
        print("ERROR:", e)

    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    delete_all_users()
