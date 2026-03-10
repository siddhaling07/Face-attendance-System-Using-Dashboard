import sys, os
# ensure project root is on sys.path so "from db.db_utils import ..." works
proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

import cv2
import os
import argparse
import subprocess
from datetime import datetime

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def capture(user_id, name, output_root="data/raw", num_images=80, cam_index=0):
    label_dir = f"{user_id}_{name.replace(' ', '_')}"
    out_dir = os.path.join(output_root, label_dir)
    ensure_dir(out_dir)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    
    print("Attempting to open camera...")
    cap = None
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_VFW, 0):
        try:
            cap = cv2.VideoCapture(cam_index, backend)
            if cap.isOpened():
                print(f"Camera opened with backend {backend}")
                break
            cap.release()
        except Exception:
            pass
    
    if not cap or not cap.isOpened():
        print("ERROR: Cannot open camera. Check camera index or drivers.")
        return
    print("Opening camera... press SPACE to capture an image, ESC or q to quit")
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from camera")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50,50), maxSize=(500,500))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

        cv2.putText(frame, f"Saved: {count}/{num_images}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        cv2.imshow("Capture (SPACE to save)", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'):  # ESC or q
            print("Quitting.")
            break
        if k == 32:  # SPACE key -> save first detected face
            if len(faces) == 0:
                print("No face detected. Try again.")
                continue

            x,y,w,h = faces[0]
            face_img = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_img, (200, 200))
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(out_dir, f"{ts}_{count}.jpg")
            cv2.imwrite(filename, face_resized)
            count += 1
            print(f"Saved image #{count} to {out_dir}")

            if count >= num_images:
                print("Captured required number of images.")
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Done capture.")
    
    print("\nAutomatically training model...")
    train_script = os.path.join(os.path.dirname(__file__), "train_lbph.py")
    result = subprocess.run([sys.executable, train_script], cwd=proj_root)
    if result.returncode == 0:
        print("✓ Model trained successfully!")
    else:
        print("✗ Model training failed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture face images for a user.")
    parser.add_argument("--user_id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--cam", type=int, default=0)
    args = parser.parse_args()
    capture(args.user_id, args.name, output_root=args.out, num_images=args.n, cam_index=args.cam)
