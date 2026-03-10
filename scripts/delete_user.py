import os, sys, shutil

proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from db.db_utils import get_connection

def delete_user(user_id):
    data_root = os.path.join(proj_root, "data", "raw")
    models_dir = os.path.join(proj_root, "models")
    model_path = os.path.join(models_dir, "lbph_model.yml")
    labels_path = os.path.join(models_dir, "labels.pkl")
    
    conn = get_connection()
    try:
        cur = conn.cursor()
        
        print(f"Deleting user {user_id} from database...")
        cur.execute("DELETE FROM attendance WHERE user_id = %s", (user_id,))
        cur.execute("DELETE FROM users WHERE user_id = %s", (user_id,))
        conn.commit()
        print(f"✓ Deleted from database")
        
        user_folder = None
        for folder in os.listdir(data_root):
            if folder.startswith(f"{user_id}_"):
                user_folder = os.path.join(data_root, folder)
                break
        
        if user_folder and os.path.isdir(user_folder):
            print(f"Deleting user images from {user_folder}...")
            shutil.rmtree(user_folder)
            print(f"✓ Deleted images")
        
        if os.path.exists(model_path):
            print("Deleting old model to force retraining...")
            os.remove(model_path)
            print(f"✓ Removed model file")
        
        if os.path.exists(labels_path):
            os.remove(labels_path)
            print(f"✓ Removed labels file")
        
        print(f"\n✓ SUCCESS: User {user_id} completely removed.")
        print("Now run: python scripts/train_lbph.py")
        
    except Exception as e:
        conn.rollback()
        print(f"ERROR: {e}")
    finally:
        cur.close()
        conn.close()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python delete_user.py <user_id>")
        sys.exit(1)
    
    user_id = sys.argv[1]
    delete_user(user_id)
