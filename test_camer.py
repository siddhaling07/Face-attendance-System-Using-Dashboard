# test_cam.py
import cv2

for idx in range(0,4):
    cap = cv2.VideoCapture(idx)
    ok = cap.isOpened()
    print(f"Camera index {idx} opened: {ok}")
    if ok:
        ret, frame = cap.read()
        print(f"  read frame: {ret}, shape: {None if frame is None else frame.shape}")
        cap.release()
    else:
        cap.release()
