"""
VISEUO - Phase 0 webcam test.

Opens the laptop webcam, draws a box around your face and shows the frame rate.
Nothing is saved to disk. Press Q in the video window to quit.
"""
import time

import cv2

CAMERA_INDEX = 0  # change to 1 if you use an external webcam


def main():
    # CAP_DSHOW makes the webcam open faster on Windows
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open the webcam.")
        print("Close other apps using it (Zoom, Teams, Camera) and try again,")
        print("or change CAMERA_INDEX at the top of this file to 1.")
        return

    # OpenCV ships with a simple face detector; we swap this for MediaPipe in Phase 1
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    prev_time = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("The webcam stopped sending frames.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
        )
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)

        # Smoothed frames-per-second counter
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now

        status = f"FPS: {fps:4.1f}   Faces: {len(faces)}   (press Q to quit)"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 0), 2)

        cv2.imshow("VISEUO - webcam test", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
