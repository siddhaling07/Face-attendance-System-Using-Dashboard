# scripts/realtime_recognize.py
# LBPH recognizer — Windows-ready, auto-close on attendance, robust imports.

import os
import sys
import time
import pickle
import cv2
from datetime import datetime, timedelta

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
CONFIDENCE_THRESHOLD = 80.0   # LBPH: lower = better match (tune after observing)
COOLDOWN_MINUTES = 5

# Load label map (supports both dict and list saved formats)
if not os.path.exists(LABELS_PATH):
    print("Model labels not found:", LABELS_PATH)
    sys.exit(1)

label_map = pickle.load(open(LABELS_PATH, "rb"))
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
        print("Unexpected labels.pkl format:", type(label_map))
        sys.exit(1)

# Load model
try:
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(MODEL_PATH)
except Exception as e:
    print("Error loading LBPH model or cv2.face not available:", e)
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

# ----- Open camera with preferred backend (DSHOW) -----
def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            print("Opened camera with backend", backend)
            return cap
        try:
            cap.release()
        except Exception:
            pass
    return None

cap = open_camera()
if not cap:
    print("Cannot open camera with available backends.")
    sys.exit(1)

print("Starting LBPH recognition. Press 'q' to quit.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80))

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
            except Exception:
                continue

            try:
                label_int, confidence = model.predict(face)
            except Exception as e:
                print("Model predict error:", e)
                continue

            # LBPH: lower confidence -> better match
            matched = confidence < CONFIDENCE_THRESHOLD

            user_id = inv.get(label_int, None)
            display_name = user_id if user_id is not None else "Unknown"

            # Debug print
            print(f"Predicted label={label_int} user_id={user_id} conf={confidence:.2f} matched={matched}")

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
                    print(f"[DB] Inserted for {user_id}, conf={confidence:.2f} ok={ok}")
                else:
                    print(f"[DB] Skipping insert for {user_id} — within cooldown.")

                # Auto-close camera on match (even if skipped)
                print(f"Match detected for {user_id} (conf={confidence:.2f}). Closing camera now.")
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
    print("Interrupted by user.")
finally:
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
