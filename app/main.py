"""
VISEUO - Phase 1 live signals.

Run from the project folder with:
    python -m app.main

Shows your webcam with a live panel: blink rate, PERCLOS, yawns and posture.
Nothing is saved; each frame is thrown away after its numbers are extracted.
"""
import time

import cv2

from app import config
from app.signals.eyes import EyeMonitor
from app.signals.posture import PostureMonitor
from app.ui.overlay import draw_landmarks, draw_panel
from app.vision.landmarks import LandmarkExtractor

WINDOW_NAME = "VISEUO - live signals"


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)  # DSHOW opens faster on Windows
    if config.USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    return cap


def main():
    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Close other apps using it (Zoom, Teams, Camera),")
        print("or change CAMERA_INDEX in app/config.py.")
        return

    print("Loading MediaPipe models...")
    extractor = LandmarkExtractor()
    eyes = EyeMonitor()
    posture = PostureMonitor()
    print("Running. Sit upright for the first few seconds so posture can calibrate.")

    fps, prev = 0.0, time.perf_counter()
    try:
        while True:
            t_read = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("The webcam stopped sending frames.")
                break

            now = time.perf_counter()
            camera_ms = (now - t_read) * 1000   # time spent waiting for the webcam
            h, w = frame.shape[:2]

            lm = extractor.process(frame)
            timings = {"camera": camera_ms, "face": lm.face_ms, "pose": lm.pose_ms}
            eye_m = eyes.update(now, lm.blendshapes, lm.face, w, h)
            post_m = posture.update(now, lm.pose, w, h)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            draw_landmarks(frame, lm.face, lm.pose)
            frame = cv2.flip(frame, 1)   # mirror view, so it feels like a mirror
            draw_panel(frame, fps, eye_m, post_m, timings)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                posture.recalibrate()
                print("Posture recalibrating: sit upright.")
            # Closing the window with the X button also quits
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
