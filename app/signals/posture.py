"""
Posture signals from the MediaPipe pose landmarks.

Everyone sits differently and every laptop camera is placed differently, so we
never compare against a fixed "perfect" posture. Instead we calibrate: for the
first few seconds (or after pressing C) you sit upright, and we save that as
YOUR baseline. Then we measure how far you drift from it.

Three measurements, all scale-free so they work at any distance:
- head height: how far the nose sits above the shoulder line, divided by
  shoulder width. It drops when you slouch or hunch forward.
- closeness: shoulder width compared with the baseline. Wider = leaning in.
- tilt: angle of the shoulder line. Changes when you lean sideways.
"""
import math
import statistics

from app import config

NOSE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER = 0, 7, 8, 11, 12


def _visible(lm) -> bool:
    return getattr(lm, "visibility", 1.0) >= config.MIN_SHOULDER_VISIBILITY


def measure(pose, frame_w, frame_h) -> dict | None:
    """Raw posture measurements for one frame, or None if shoulders aren't visible."""
    if pose is None:
        return None
    ls, rs, nose = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER], pose[NOSE]
    if not (_visible(ls) and _visible(rs)):
        return None

    lx, ly = ls.x * frame_w, ls.y * frame_h
    rx, ry = rs.x * frame_w, rs.y * frame_h
    nx, ny = nose.x * frame_w, nose.y * frame_h

    shoulder_width = math.dist((lx, ly), (rx, ry))
    if shoulder_width < 1:
        return None
    mid_y = (ly + ry) / 2
    head_height = (mid_y - ny) / shoulder_width            # image y grows downward
    tilt_deg = math.degrees(math.atan2(ly - ry, lx - rx))  # 0 when shoulders are level

    return {"head_height": head_height, "shoulder_width": shoulder_width, "tilt_deg": tilt_deg}


class PostureMonitor:
    def __init__(self):
        self.baseline = None
        self._calib_samples = []
        self._calib_start = None
        self.bad_since = None

    def recalibrate(self):
        self.baseline = None
        self._calib_samples = []
        self._calib_start = None
        self.bad_since = None

    def update(self, now, pose, frame_w, frame_h) -> dict:
        m = measure(pose, frame_w, frame_h)
        if m is None:
            self.bad_since = None
            return {"status": "Shoulders not visible", "score": None,
                    "calibrating": self.baseline is None, "calib_left": None,
                    "bad_minutes": 0.0}

        # --- Calibration phase: collect upright samples ---
        if self.baseline is None:
            if self._calib_start is None:
                self._calib_start = now
            self._calib_samples.append(m)
            left = config.POSTURE_CALIBRATION_SECONDS - (now - self._calib_start)
            if left > 0:
                return {"status": "Calibrating: sit upright", "score": None,
                        "calibrating": True, "calib_left": left, "bad_minutes": 0.0}
            self.baseline = {k: statistics.median(s[k] for s in self._calib_samples)
                             for k in m}

        # --- Compare with the baseline ---
        b = self.baseline
        slouch = (b["head_height"] - m["head_height"]) / max(abs(b["head_height"]), 1e-6)
        closeness = m["shoulder_width"] / b["shoulder_width"]
        tilt = abs((m["tilt_deg"] - b["tilt_deg"] + 180) % 360 - 180)  # safe around +/-180

        penalties = {
            "Slouching": max(0.0, slouch - config.SLOUCH_TOLERANCE) * 300,
            "Too close to screen": max(0.0, closeness - config.CLOSE_TOLERANCE) * 300,
            "Leaning sideways": max(0.0, tilt - config.TILT_TOLERANCE_DEG) * 4,
        }
        score = max(0.0, 100.0 - sum(penalties.values()))
        worst = max(penalties, key=penalties.get)
        status = "Good" if penalties[worst] == 0 else worst

        if score < config.BAD_POSTURE_SCORE:
            if self.bad_since is None:
                self.bad_since = now
        else:
            self.bad_since = None
        bad_minutes = (now - self.bad_since) / 60 if self.bad_since is not None else 0.0

        return {"status": status, "score": score, "calibrating": False, "calib_left": None,
                "bad_minutes": bad_minutes, "slouch": slouch, "closeness": closeness,
                "tilt": tilt}
