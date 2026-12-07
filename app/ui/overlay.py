"""
Debug overlay drawn on the live video (Phase 1).

This is a developer view to check the signals are working. In Phase 3 it is
replaced by a proper tray app, and the video window goes away.
"""
import cv2
import numpy as np

from app.signals.eyes import EYE_A, EYE_B
from app.signals.heart import region_polygons
from app.signals.posture import NOSE, LEFT_SHOULDER, RIGHT_SHOULDER

GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
RED = (60, 60, 230)
WHITE = (235, 235, 235)
GREY = (160, 160, 160)
CYAN = (230, 200, 60)


def draw_landmarks(frame, face, pose):
    """Small dots on the eyes and a line across the shoulders (drawn before mirroring)."""
    h, w = frame.shape[:2]
    if face is not None:
        for i in EYE_A + EYE_B:
            cv2.circle(frame, (int(face[i].x * w), int(face[i].y * h)), 1, CYAN, -1)
        # Skin regions used for heart rate (forehead + cheeks)
        cv2.polylines(frame, region_polygons(face, w, h), True, (120, 120, 255), 1, cv2.LINE_AA)
    if pose is not None:
        ls, rs, nose = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER], pose[NOSE]
        p_ls = (int(ls.x * w), int(ls.y * h))
        p_rs = (int(rs.x * w), int(rs.y * h))
        p_mid = ((p_ls[0] + p_rs[0]) // 2, (p_ls[1] + p_rs[1]) // 2)
        p_nose = (int(nose.x * w), int(nose.y * h))
        cv2.line(frame, p_ls, p_rs, CYAN, 2)
        cv2.line(frame, p_mid, p_nose, CYAN, 1)


def _fmt(value, pattern, missing="--"):
    return missing if value is None else pattern.format(value)


def draw_pulse_wave(frame, wave, quality):
    """Live pulse waveform along the bottom of the video (last 5 s)."""
    if wave is None or len(wave) < 10:
        return
    h, w = frame.shape[:2]
    seg = np.asarray(wave[-150:], float)          # 5 s at 30 Hz
    span = seg.max() - seg.min()
    if span <= 0:
        return
    strip_h, y_base = 50, h - 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_base - strip_h - 6), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
    xs = np.linspace(10, w - 10, len(seg))
    ys = y_base - (seg - seg.min()) / span * strip_h
    pts = np.column_stack([xs, ys]).astype(np.int32)
    colour = GREEN if quality == "good" else ORANGE if quality == "fair" else GREY
    cv2.polylines(frame, [pts], False, colour, 2, cv2.LINE_AA)


def draw_panel(frame, fps, eyes, posture, timings=None, heart=None):
    """Info panel, drawn on the side bar next to the video."""
    lines = []

    lines.append((f"VISEUO   FPS {fps:4.1f}", WHITE))
    if timings:
        lines.append((f"ms: camera {timings['camera']:.0f}  face {timings['face']:.0f}"
                      f"  pose {timings['pose']:.0f}", GREY))

    if heart is not None:
        if heart["warming_up"]:
            lines.append((f"Heart rate: measuring... {heart['seconds_collected']:.0f}s", GREY))
        elif heart["bpm"] is None:
            lines.append(("Heart rate: weak signal, hold still / add light", ORANGE))
        else:
            colour = GREEN if heart["quality"] == "good" else ORANGE
            lines.append((f"Heart rate: {heart['bpm']:.0f} bpm ({heart['quality']}, "
                          f"SNR {heart['snr_db']:.1f} dB)", colour))

    if not eyes["face_found"]:
        lines.append(("Face: not found", ORANGE))
    if eyes["warming_up"]:
        lines.append(("Blinks/min: measuring...", GREY))
    else:
        lines.append((f"Blinks/min: {_fmt(eyes['blinks_per_min'], '{:.0f}')}"
                      f"   (total {eyes.get('total_blinks', 0)})", WHITE))
    lines.append((f"Eyes closed (PERCLOS): {_fmt(eyes['perclos'], '{:.1f}')} %", WHITE))
    lines.append((f"Yawns (last 5 min): {eyes['yawns']}", WHITE))
    if eyes.get("ear") is not None:
        open_txt = _fmt(eyes.get("ear_open"), "{:.2f}", "learning")
        lines.append((f"EAR {eyes['ear']:.2f} (open {open_txt})  blink {eyes.get('blink_score', 0):.2f}"
                      f"  low {_fmt(eyes.get('min_ear_ratio'), '{:.2f}')}", GREY))

    if posture["calibrating"] and posture["calib_left"] is not None:
        lines.append((f"Posture: sit upright... {posture['calib_left']:.0f}s", ORANGE))
    elif posture["score"] is None:
        lines.append((f"Posture: {posture['status']}", ORANGE))
    else:
        score = posture["score"]
        colour = GREEN if score >= 80 else ORANGE if score >= 60 else RED
        lines.append((f"Posture: {posture['status']} ({score:.0f}/100)", colour))
        if posture["bad_minutes"] >= 0.1:
            lines.append((f"Bad posture for {posture['bad_minutes']:.1f} min", RED))

    lines.append(("C = recalibrate posture   Q = quit", GREY))

    pad, line_h = 10, 24
    box_w, box_h = min(400, frame.shape[1]), pad * 2 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)

    for i, (text, colour) in enumerate(lines):
        y = pad + line_h * (i + 1) - 6
        cv2.putText(frame, text, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
