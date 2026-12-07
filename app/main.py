"""
VISEUO - Phase 1 live signals.

Run from the project folder with:
    python -m app.main                 (normal)
    python -m app.main --no-mjpg       (webcam's uncompressed format; can help heart rate)
    python -m app.main --lock-camera   (freeze exposure/white balance after 3 s; steadier heart rate)
    python -m app.main --note "after squats, phone said 96"   (label for recordings)

Keys in the video window:
    C = recalibrate posture   R = start/stop recording numbers   Q = quit
    [ / ] = shorter / longer exposure, - / = = lower / higher gain (only with --lock-camera)

Nothing visual is saved; each frame is thrown away after its numbers are extracted.
"""
import argparse
import time

import cv2
import numpy as np

from app import config
from app.signals.eyes import EyeMonitor
from app.signals.heart import HeartRateMonitor, region_means
from app.signals.posture import PostureMonitor, measure as measure_posture
from app.storage.recorder import SessionRecorder
from app.ui.overlay import RED, draw_landmarks, draw_panel, draw_pulse_wave
from app.vision.landmarks import LandmarkExtractor

WINDOW_NAME = "VISEUO - live signals"


def parse_args():
    parser = argparse.ArgumentParser(description="VISEUO live signals")
    parser.add_argument("--no-mjpg", action="store_true",
                        help="use the webcam's uncompressed format instead of MJPG")
    parser.add_argument("--note", default="", help="text saved with any recording")
    parser.add_argument("--lock-camera", action="store_true",
                        help="after 3 s, freeze the webcam's exposure and white balance")
    return parser.parse_args()


def lock_camera(cap) -> bool:
    """
    Freeze automatic exposure and white balance at their current values.

    Webcams constantly re-adjust brightness and colour, and those small changes
    are bigger than the colour change caused by the pulse. Not every webcam
    supports this; we report what the driver accepted.
    """
    exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    wb = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
    ok_auto = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)   # DirectShow: 0.25 = manual, 0.75 = auto
    ok_exp = cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    ok_awb = cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    ok_wb = cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb) if wb > 0 else False
    if exposure > config.MAX_EXPOSURE:      # never lock at a frame-rate-killing exposure
        cap.set(cv2.CAP_PROP_EXPOSURE, config.MAX_EXPOSURE)
        exposure = config.MAX_EXPOSURE
    print(f"Camera lock: exposure {exposure} (manual: {ok_auto and ok_exp}), "
          f"white balance {wb} (manual: {ok_awb})")
    return ok_auto and ok_exp


def open_camera(use_mjpg):
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)  # DSHOW opens faster on Windows
    if use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    return cap


def camera_format(cap) -> str:
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    text = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ")
    return text or "unknown"


def main():
    args = parse_args()
    use_mjpg = config.USE_MJPG and not args.no_mjpg
    cap = open_camera(use_mjpg)
    if not cap.isOpened():
        print("Could not open the webcam. Close other apps using it (Zoom, Teams, Camera),")
        print("or change CAMERA_INDEX in app/config.py.")
        return
    print(f"Camera format: {camera_format(cap)}  (MJPG requested: {use_mjpg})")

    print("Loading MediaPipe models...")
    extractor = LandmarkExtractor()
    eyes = EyeMonitor()
    posture = PostureMonitor()
    heart = HeartRateMonitor()
    recorder = SessionRecorder()
    print("Running. Sit upright for the first few seconds so posture can calibrate.")

    fps, prev = 0.0, time.perf_counter()
    start_time = prev
    camera_locked = False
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

            if args.lock_camera and not camera_locked and now - start_time > 3.0:
                camera_locked = lock_camera(cap)
                heart.reset()           # samples from before the lock don't match
                if not camera_locked:
                    args.lock_camera = False   # driver refused; don't keep retrying

            lm = extractor.process(frame)
            timings = {"camera": camera_ms, "face": lm.face_ms, "pose": lm.pose_ms}
            eye_m = eyes.update(now, lm.blendshapes, lm.face, w, h)
            post_m = posture.update(now, lm.pose, w, h)
            heart_m = heart.update(now, frame, lm.face)   # must run before anything is drawn on the frame

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            if recorder.active:
                raw_posture = measure_posture(lm.pose, w, h) or {}
                rgb = heart.last_rgb or (None, None, None)
                regions = region_means(frame, heart.last_polys) if heart.last_polys else [None] * 3
                fh, lc, rc = [r or (None, None, None) for r in regions]
                bs = lm.blendshapes
                recorder.write({
                    "t": round(now, 4), "face_found": int(lm.face is not None),
                    "skin_r": rgb[0], "skin_g": rgb[1], "skin_b": rgb[2],
                    "fh_r": fh[0], "fh_g": fh[1], "fh_b": fh[2],
                    "lc_r": lc[0], "lc_g": lc[1], "lc_b": lc[2],
                    "rc_r": rc[0], "rc_g": rc[1], "rc_b": rc[2],
                    "exposure": cap.get(cv2.CAP_PROP_EXPOSURE), "camera_locked": int(camera_locked),
                    "ear": eye_m.get("ear"), "ear_open": eye_m.get("ear_open"),
                    "blink_score": eye_m.get("blink_score"),
                    "jaw_open": bs.get("jawOpen"),
                    "brow_down": (bs.get("browDownLeft", 0) + bs.get("browDownRight", 0)) / 2 if bs else None,
                    "posture_score": post_m.get("score"),
                    "head_height": raw_posture.get("head_height"),
                    "shoulder_width": raw_posture.get("shoulder_width"),
                    "tilt_deg": raw_posture.get("tilt_deg"),
                    "hr_bpm": heart_m.get("bpm"), "hr_snr_db": heart_m.get("snr_db"),
                    "camera_ms": round(camera_ms, 1), "fps": round(fps, 1),
                })

            draw_landmarks(frame, lm.face, lm.pose)
            frame = cv2.flip(frame, 1)   # mirror view, so it feels like a mirror
            draw_pulse_wave(frame, heart_m["wave"], heart_m["quality"])
            sidebar = np.full((h, config.SIDEBAR_WIDTH, 3), 30, np.uint8)
            draw_panel(sidebar, fps, eye_m, post_m, timings, heart_m)
            if camera_locked:
                skin = heart.last_rgb
                bright = f"{sum(skin) / 3:.0f}" if skin else "--"
                colour = (80, 200, 80) if skin and 110 <= sum(skin) / 3 <= 170 else (0, 165, 255)
                cv2.putText(sidebar, f"Exposure {cap.get(cv2.CAP_PROP_EXPOSURE):.0f}  gain "
                            f"{cap.get(cv2.CAP_PROP_GAIN):.0f}  skin brightness {bright}",
                            (10, h - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
                cv2.putText(sidebar, "Exposure: [ shorter  ] longer (max -4)",
                            (10, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
                cv2.putText(sidebar, "Gain: - lower  = higher   (aim for 110-170)",
                            (10, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
            if recorder.active:
                cv2.circle(sidebar, (20, h - 25), 8, RED, -1)
                cv2.putText(sidebar, f"REC {recorder.elapsed():.0f}s  (R to stop)", (36, h - 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 1, cv2.LINE_AA)
            else:
                cv2.putText(sidebar, "R = record numbers (no video)", (10, h - 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, np.hstack([frame, sidebar]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                posture.recalibrate()
                print("Posture recalibrating: sit upright.")
            if camera_locked and key in (ord("["), ord("]")):
                step = 1 if key == ord("]") else -1          # DirectShow exposure is in steps of 2x
                # -4 = 1/16 s per frame = 15 FPS. Longer than that and the frame rate collapses.
                new_exp = min(cap.get(cv2.CAP_PROP_EXPOSURE) + step, config.MAX_EXPOSURE)
                cap.set(cv2.CAP_PROP_EXPOSURE, new_exp)
                heart.reset()                                 # old samples were at a different brightness
                print(f"Exposure set to {cap.get(cv2.CAP_PROP_EXPOSURE):.0f}")
            if camera_locked and key in (ord("-"), ord("=")):
                step = config.GAIN_STEP if key == ord("=") else -config.GAIN_STEP
                cap.set(cv2.CAP_PROP_GAIN, max(0, cap.get(cv2.CAP_PROP_GAIN) + step))
                heart.reset()
                print(f"Gain set to {cap.get(cv2.CAP_PROP_GAIN):.0f}")
            if key in (ord("r"), ord("R")):
                if recorder.active:
                    recorder.stop_recording()
                else:
                    note = (f"{args.note} | camera={camera_format(cap)} | "
                            f"locked={camera_locked}").strip(" |")
                    recorder.start_recording(note)
            # Closing the window with the X button also quits
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        recorder.stop_recording()
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
