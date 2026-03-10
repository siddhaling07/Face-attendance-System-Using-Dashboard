import cv2
import time

print("=" * 60)
print("CAMERA TEST")
print("=" * 60)

backends_to_try = [
    (0, "Default"),
    (cv2.CAP_DSHOW, "DSHOW (DirectShow)"),
    (cv2.CAP_MSMF, "MSMF (Windows Media Foundation)"),
    (cv2.CAP_VFW, "VFW (Video for Windows)"),
]

print("\nTesting camera indices: 0, 1, 2, 3")
print("Testing backends: Default, DSHOW, MSMF, VFW\n")

found_cameras = []

for cam_index in range(4):
    for backend_id, backend_name in backends_to_try:
        try:
            cap = cv2.VideoCapture(cam_index, backend_id)
            time.sleep(0.5)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    found_cameras.append((cam_index, backend_id, backend_name))
                    print(f"[OK] Camera {cam_index} with {backend_name} backend - SUCCESS")
                cap.release()
            
        except Exception as e:
            pass

print("\n" + "=" * 60)

if found_cameras:
    print(f"FOUND {len(found_cameras)} working camera(s):")
    for cam_idx, backend_id, backend_name in found_cameras:
        print(f"  - Camera {cam_idx} with {backend_name} (backend {backend_id})")
    
    print("\nTo use different camera, edit scripts/realtime_recognize.py:")
    print(f"  Line 84: cap = cv2.VideoCapture({found_cameras[0][0]}, {found_cameras[0][1]})")
else:
    print("NO CAMERAS FOUND")
    print("\nTroubleshooting:")
    print("  1. Check camera is plugged in and not in use")
    print("  2. Check Windows Device Manager for camera")
    print("  3. Try restarting the application")
    print("  4. Try different USB port")

print("=" * 60)
