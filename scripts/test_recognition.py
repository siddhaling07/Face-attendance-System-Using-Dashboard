import os
import sys
import cv2
import pickle
import numpy as np

proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

MODEL_PATH = os.path.join(proj_root, "models", "lbph_model.yml")
LABELS_PATH = os.path.join(proj_root, "models", "labels.pkl")
DATA_ROOT = os.path.join(proj_root, "data", "raw")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

print("=" * 60)
print("FACE RECOGNITION TEST")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model not found at", MODEL_PATH)
    print("Run: python scripts/train_lbph.py")
    sys.exit(1)

if not os.path.exists(LABELS_PATH):
    print("ERROR: Labels not found at", LABELS_PATH)
    sys.exit(1)

try:
    label_map = pickle.load(open(LABELS_PATH, "rb"))
    print(f"✓ Loaded labels: {label_map}")
except Exception as e:
    print(f"ERROR loading labels: {e}")
    sys.exit(1)

try:
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(MODEL_PATH)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"ERROR loading model: {e}")
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
inv = {v: k for k, v in label_map.items()}

print("\nTesting with training images from data/raw...")
print("-" * 60)

test_count = 0
matched_count = 0
CONFIDENCE_THRESHOLD = 70.0

for folder in sorted(os.listdir(DATA_ROOT)):
    folder_path = os.path.join(DATA_ROOT, folder)
    if not os.path.isdir(folder_path):
        continue
    
    user_id = folder.split("_")[0]
    print(f"\nUser {user_id}:")
    
    imgs = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".png", ".jpeg"))][:3]
    
    for img_name in imgs:
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"  ✗ Could not read {img_name}")
            continue
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.resize(gray, (200, 200))
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        try:
            label_int, confidence = model.predict(gray)
            predicted_user = inv.get(label_int, "Unknown")
            matched = confidence < CONFIDENCE_THRESHOLD
            test_count += 1
            if matched:
                matched_count += 1
            
            status = "✓" if matched else "✗"
            print(f"  {status} {img_name[:20]}: conf={confidence:.1f} pred={predicted_user}")
        except Exception as e:
            print(f"  ✗ Error predicting {img_name}: {e}")

print("\n" + "=" * 60)
print(f"Results: {matched_count}/{test_count} matched")
print(f"Accuracy: {100*matched_count//test_count if test_count > 0 else 0}%")
print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
print("=" * 60)

if matched_count == test_count:
    print("✓ Recognition working perfectly!")
elif matched_count > test_count * 0.8:
    print("✓ Recognition working well!")
else:
    print("✗ Recognition needs improvement. Try:")
    print("  1. Increase CONFIDENCE_THRESHOLD in realtime_recognize.py")
    print("  2. Capture more diverse images (different angles, lighting)")
    print("  3. Re-run: python scripts/train_lbph.py")
