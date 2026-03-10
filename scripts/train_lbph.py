# scripts/train_lbph.py
import os
import cv2
import numpy as np
import pickle
import tempfile

proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_root = os.path.join(proj_root, "data", "raw")
models_dir = os.path.join(proj_root, "models")
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(models_dir, "lbph_model.yml")
labels_path = os.path.join(models_dir, "labels.pkl")

def preprocess(img):
    try:
        if img is None:
            return None
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        img = cv2.resize(img, (200, 200))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        return img
    except Exception:
        return None

def load_training_data():
    faces = []
    labels = []
    label_map = {}
    label_id = 0

    for folder in sorted(os.listdir(data_root)):
        folder_path = os.path.join(data_root, folder)
        if not os.path.isdir(folder_path):
            continue

        user_id = folder.split("_")[0]
        label_map[user_id] = label_id
        print(f"Training for user {user_id} (label {label_id})")

        for img_name in sorted(os.listdir(folder_path)):
            if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)

            processed = preprocess(img)
            if processed is None:
                print(f"  Skipped unreadable/corrupt image: {img_path}")
                continue

            faces.append(processed)
            labels.append(label_id)

            # augmentation
            flipped = cv2.flip(processed, 1)
            faces.append(flipped)
            labels.append(label_id)

        label_id += 1

    return faces, labels, label_map

def safe_save(model, path):
    fd, tmp = tempfile.mkstemp(prefix="tmp_lbph_", dir=models_dir)
    os.close(fd)
    try:
        model.save(tmp)
        os.replace(tmp, path)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise e

def main():
    faces, labels, label_map = load_training_data()

    if len(faces) == 0:
        print("No training data found.")
        return

    faces_np = np.array(faces)
    labels_np = np.array(labels)

    print("Number of training images:", len(faces_np))
    print("Training LBPH model...")

    try:
        print(f"Training LBPH with {len(set(labels_np))} users and {len(faces_np)} samples...")
        model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        model.train(faces_np, labels_np)
        print("✓ Model trained successfully")
    except Exception as e:
        print("ERROR during LBPH training:", str(e))
        return

    safe_save(model, model_path)
    print("Model saved:", model_path)

    with open(labels_path, "wb") as f:
        pickle.dump(label_map, f)
    print("Labels saved:", labels_path)

    print("Training complete.")

if __name__ == "__main__":
    main()
