"""
Session recorder: saves the numbers VISEUO measures, one row per frame, to a CSV.

No images are ever written: only timestamps and measurements such as the
average skin colour, eye openness and posture score. These files are used to
tune the algorithms on real data and, later, to train the stress model.

Files go to the recordings/ folder, which .gitignore keeps off GitHub.
"""
import csv
import time
from datetime import datetime

from app import config

COLUMNS = [
    "t", "face_found", "skin_r", "skin_g", "skin_b",
    "fh_r", "fh_g", "fh_b", "lc_r", "lc_g", "lc_b", "rc_r", "rc_g", "rc_b",   # forehead, cheeks
    "exposure", "camera_locked",
    "ear", "ear_open", "blink_score", "jaw_open", "brow_down",
    "posture_score", "head_height", "shoulder_width", "tilt_deg",
    "hr_bpm", "hr_snr_db", "camera_ms", "fps", "note",
]


class SessionRecorder:
    def __init__(self):
        self.file = None
        self.writer = None
        self.path = None
        self.start = None
        self.rows = 0

    @property
    def active(self) -> bool:
        return self.file is not None

    def start_recording(self, note=""):
        config.RECORDINGS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = config.RECORDINGS_DIR / f"session_{stamp}.csv"
        self.file = open(self.path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=COLUMNS)
        self.writer.writeheader()
        self.start = time.perf_counter()
        self.rows = 0
        self.note = note
        print(f"Recording numbers to {self.path}")

    def stop_recording(self):
        if self.file:
            self.file.close()
            print(f"Saved {self.rows} rows ({self.elapsed():.0f} s) to {self.path}")
        self.file = None
        self.writer = None

    def elapsed(self) -> float:
        return time.perf_counter() - self.start if self.start else 0.0

    def write(self, row: dict):
        if not self.active:
            return
        row = {k: ("" if row.get(k) is None else row.get(k)) for k in COLUMNS}
        row["note"] = self.note if self.rows == 0 else ""
        self.writer.writerow(row)
        self.rows += 1
