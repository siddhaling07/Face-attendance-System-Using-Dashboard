# scripts/realtime_recognize.py
# LBPH recognizer — Windows-ready, auto-close on attendance, robust imports.

import os
import sys
import time
import pickle
import cv2
from datetime import datetime, timedelta

sys.stdout.reconfigure(line_buffering=True)

# --- Ensure project root is on sys.path (works on Windows) ---
proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

# Now imports from your project will work
from db.db_utils import insert_attendance, get_last_attendance

# Paths
MODEL_PATH = os.path.join(proj_root, "models", "lbph_model.yml")
LABELS_PATH = os.path.join(proj_root, "models", "labels.pkl")
DATA_ROOT = os.path.join(proj_root, "data", "raw")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Parameters
CONFIDENCE_THRESHOLD = 70.0  # LBPH: lower = better match; good range is 50-80
COOLDOWN_MINUTES = 5

# Load label map (supports both dict and list saved formats)
if not os.path.exists(LABELS_PATH):
    print("ERROR: Model labels not found at:", LABELS_PATH, flush=True)
    print("Please register users and capture images first.", flush=True)
    sys.exit(1)

if not os.path.exists(MODEL_PATH):
    print("ERROR: LBPH model not found at:", MODEL_PATH, flush=True)
    print("Please register users and capture images first.", flush=True)
    sys.exit(1)

try:
    label_map = pickle.load(open(LABELS_PATH, "rb"))
except Exception as e:
    print("ERROR: Failed to load labels:", e, flush=True)
    sys.exit(1)
if isinstance(label_map, dict):
    # dict: user_id -> int
    inv = {v: k for k, v in label_map.items()}
elif isinstance(label_map, (list, tuple)):
    # list: [user_id0, user_id1, ...] => index -> user_id
    inv = {i: uid for i, uid in enumerate(label_map)}
else:
    # fallback: try if it's an array-like
    try:
        inv = {int(v): k for k, v in dict(label_map).items()}
    except Exception:
        print("Unexpected labels.pkl format:", type(label_map), flush=True)
        sys.exit(1)

# Load model
try:
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(MODEL_PATH)
    
    file_size = os.path.getsize(MODEL_PATH)
    if file_size < 1000:
        print(f"ERROR: Model file is too small ({file_size} bytes). Re-train with: python scripts/train_lbph.py", flush=True)
        sys.exit(1)
    
    print(f"Model loaded successfully from {MODEL_PATH} ({file_size} bytes)", flush=True)
except AttributeError:
    print("ERROR: OpenCV face module not available. Install opencv-contrib-python.", flush=True)
    sys.exit(1)
except Exception as e:
    print("ERROR: Failed to load LBPH model:", e, flush=True)
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# ----- Open camera with preferred backend (DSHOW) -----
def open_camera():
    print("Attempting to open camera...", flush=True)
    backends_to_try = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_VFW, 0]
    for i, backend in enumerate(backends_to_try):
        try:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                print(f"[OK] Camera opened successfully with backend {backend}", flush=True)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                return cap
            cap.release()
        except Exception as e:
            print(f"[FAIL] Backend {backend} failed: {e}", flush=True)
            pass
    return None

cap = open_camera()
if not cap:
    print("ERROR: Cannot open camera. Check:", flush=True)
    print("  1. Camera is connected and not in use", flush=True)
    print("  2. Camera drivers are installed", flush=True)
    print("  3. Try changing cv2.VideoCapture(0) to cv2.VideoCapture(1) in this script", flush=True)
    sys.exit(1)

print("Starting LBPH recognition. Press 'q' to quit.", flush=True)
print(f"Label map contains {len(inv)} users: {list(inv.values())}", flush=True)
print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}", flush=True)
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.", flush=True)
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50,50), maxSize=(500,500))

        # If no faces, just show frame and continue
        if len(faces) == 0:
            cv2.imshow("LBPH Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Process each detected face (stop after first matched to avoid duplicates)
        matched_any = False
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            try:
                face = cv2.resize(face, (200, 200))
                clahe_face = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                face = clahe_face.apply(face)
                face = cv2.GaussianBlur(face, (3, 3), 0)
            except Exception:
                continue

            try:
                label_int, confidence = model.predict(face)
            except Exception as e:
                print(f"Model predict error: {e}", flush=True)
                continue

            user_id = inv.get(label_int, None)
            display_name = user_id if user_id is not None else "Unknown"
            
            matched = confidence < CONFIDENCE_THRESHOLD
            confidence_str = f"{confidence:.1f}"
            status = "[MATCH]" if matched else "[NO_MATCH]"

            print(f"{status} Label={label_int} User={user_id} Conf={confidence_str}/{CONFIDENCE_THRESHOLD}", flush=True)

            color = (0,255,0) if matched else (0,0,255)
            text = f"{display_name} {confidence:.1f}" if matched else f"Unknown {confidence:.1f}"
            cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # If a match found, handle DB and exit (or skip insert due to cooldown)
            if matched and user_id:
                matched_any = True

                last = get_last_attendance(user_id)
                should_insert = True
                if last:
                    if datetime.now() - last < timedelta(minutes=COOLDOWN_MINUTES):
                        should_insert = False

                if should_insert:
                    ok = insert_attendance(user_id, display_name, float(confidence))
                    print(f"[DB] Inserted for {user_id}, conf={confidence:.2f} ok={ok}", flush=True)
                else:
                    print(f"[DB] Skipping insert for {user_id} — within cooldown.", flush=True)

                # Auto-close camera on match (even if skipped)
                print(f"Match detected for {user_id} (conf={confidence:.2f}). Closing camera now.", flush=True)
                cap.release()
                cv2.destroyAllWindows()
                time.sleep(0.3)
                sys.exit(0)

            # If not matched, continue to next detected face (maybe someone else in frame)
        # end for faces

        # If no matched face triggered exit, show frame and continue
        cv2.imshow("LBPH Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Interrupted by user.", flush=True)
finally:
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
