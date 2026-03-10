# scripts/delete_all_users.py

import os, sys, shutil

# --- FIX: make sure project root is importable ---
proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)
# -------------------------------------------------

from db.db_utils import get_connection


def delete_all_users():
    data_root = os.path.join(proj_root, "data", "raw")
    models_dir = os.path.join(proj_root, "models")
    model_path = os.path.join(models_dir, "lbph_model.yml")
    labels_path = os.path.join(models_dir, "labels.pkl")
    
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
        
        print("Deleting all training images...")
        for folder in os.listdir(data_root):
            folder_path = os.path.join(data_root, folder)
            if os.path.isdir(folder_path):
                shutil.rmtree(folder_path)
        
        if os.path.exists(model_path):
            os.remove(model_path)
            print("Deleted model file")
        
        if os.path.exists(labels_path):
            os.remove(labels_path)
            print("Deleted labels file")
        
        print("\nSUCCESS: All users, records, images, and model deleted.")

    except Exception as e:
        conn.rollback()
        print("ERROR:", e)

    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    delete_all_users()
