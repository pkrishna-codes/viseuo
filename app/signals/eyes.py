"""
Eye and fatigue signals.

- Blink rate: blinks per minute over the last 60 seconds.
- PERCLOS: percentage of time the eyes were closed over the last 60 seconds,
  a standard drowsiness measure.
- Yawns: mouth wide open for 1.5 s or more, counted over the last 5 minutes.
- EAR (Eye Aspect Ratio): a classic geometric measure of how open the eyes are,
  computed from the face landmarks.

"Eyes closed" needs two signals to agree:
  1. MediaPipe's eyeBlink blendshape score is high, AND
  2. EAR is well below YOUR normal open-eye EAR (learned from the last 30 s).
Either signal alone gives false alarms: a big smile raises the blink score,
and looking down lowers EAR. Together they are much more reliable.
"""
import math
from collections import deque

from app import config

# Six landmarks around each eye, in the order p1..p6 used by the EAR formula
# (p1/p4 = corners, p2/p3 = upper lid, p5/p6 = lower lid).
EYE_A = (33, 160, 158, 133, 153, 144)
EYE_B = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(face, eye_idx, frame_w, frame_h) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|). Roughly 0.25-0.35 open, under 0.15 closed."""
    p = [(face[i].x * frame_w, face[i].y * frame_h) for i in eye_idx]
    vertical = math.dist(p[1], p[5]) + math.dist(p[2], p[4])
    horizontal = 2 * math.dist(p[0], p[3])
    return vertical / horizontal if horizontal > 0 else 0.0


class EyeMonitor:
    def __init__(self):
        self.start_time = None
        self.samples = deque()        # (time, eyes_closed) for PERCLOS
        self.blink_times = deque()
        self.yawn_times = deque()
        self.closed_since = None
        self.mouth_open_since = None
        self.yawn_counted = False
        self.ear_history = deque()    # (time, ear) to learn the open-eye EAR
        self.ear_open = None          # this person's normal open-eye EAR
        self._frames = 0
        self.total_blinks = 0         # since the app started (handy for testing)
        self.min_ear_ratio = None     # lowest EAR ratio seen recently (for tuning)

    def _update_ear_baseline(self, now, ear):
        self.ear_history.append((now, ear))
        cutoff = now - config.EAR_BASELINE_SECONDS
        while self.ear_history and self.ear_history[0][0] < cutoff:
            self.ear_history.popleft()
        self._frames += 1
        # Recompute a few times per second; eyes are open most of the time,
        # so the 70th percentile of recent EAR values is a good "open" level.
        if self._frames % 10 == 0 and len(self.ear_history) >= 30:
            values = sorted(e for _, e in self.ear_history)
            self.ear_open = values[int(0.7 * (len(values) - 1))]

    def _prune(self, now):
        cutoff = now - config.EYE_WINDOW_SECONDS
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        while self.blink_times and self.blink_times[0] < cutoff:
            self.blink_times.popleft()
        yawn_cutoff = now - config.YAWN_WINDOW_SECONDS
        while self.yawn_times and self.yawn_times[0] < yawn_cutoff:
            self.yawn_times.popleft()

    def update(self, now, blendshapes, face=None, frame_w=640, frame_h=480) -> dict:
        if self.start_time is None:
            self.start_time = now
        self._prune(now)

        if not blendshapes:
            # No face this frame: don't guess, just report the current numbers
            self.closed_since = None
            self.mouth_open_since = None
            return self.metrics(now, face_found=False)

        # --- Blinks and PERCLOS ---
        blink_score = (blendshapes.get("eyeBlinkLeft", 0.0) + blendshapes.get("eyeBlinkRight", 0.0)) / 2
        ear = None
        if face is not None:
            ear = (eye_aspect_ratio(face, EYE_A, frame_w, frame_h)
                   + eye_aspect_ratio(face, EYE_B, frame_w, frame_h)) / 2
            self._update_ear_baseline(now, ear)

        closed = blink_score > config.EYE_CLOSED_THRESHOLD
        ear_ratio = None
        learning = ear is not None and not self.ear_open   # first ~2 s: open-eye EAR not known yet
        if ear is not None and self.ear_open:
            ear_ratio = ear / self.ear_open
            closed = closed and ear_ratio < config.EAR_CLOSED_RATIO
            # Track the deepest eye closure of the last few seconds (slowly forgets)
            if self.min_ear_ratio is None or ear_ratio < self.min_ear_ratio:
                self.min_ear_ratio = ear_ratio
            else:
                self.min_ear_ratio = min(1.0, self.min_ear_ratio + 0.002)  # ~10 s memory

        if not learning:
            self.samples.append((now, closed))
            if closed and self.closed_since is None:
                self.closed_since = now
            elif not closed and self.closed_since is not None:
                duration = now - self.closed_since
                if duration <= config.MAX_BLINK_SECONDS:
                    self.blink_times.append(now)
                    self.total_blinks += 1
                self.closed_since = None

        # --- Yawns ---
        jaw_open = blendshapes.get("jawOpen", 0.0)
        if jaw_open > config.YAWN_THRESHOLD:
            if self.mouth_open_since is None:
                self.mouth_open_since = now
                self.yawn_counted = False
            elif not self.yawn_counted and now - self.mouth_open_since >= config.YAWN_MIN_SECONDS:
                self.yawn_times.append(now)
                self.yawn_counted = True
        else:
            self.mouth_open_since = None

        m = self.metrics(now, face_found=True)
        m["blink_score"] = blink_score
        m["ear"] = ear
        m["ear_open"] = self.ear_open
        m["ear_ratio"] = ear_ratio
        return m

    def metrics(self, now, face_found=True) -> dict:
        elapsed = now - self.start_time if self.start_time is not None else 0.0
        window = min(elapsed, config.EYE_WINDOW_SECONDS)
        warming_up = elapsed < 10   # too little data for a fair rate

        blinks_per_min = None
        if not warming_up and window > 0:
            blinks_per_min = len(self.blink_times) * 60.0 / window

        perclos = None
        if self.samples:
            perclos = 100.0 * sum(1 for _, c in self.samples if c) / len(self.samples)

        return {
            "face_found": face_found,
            "warming_up": warming_up,
            "blinks_per_min": blinks_per_min,
            "perclos": perclos,
            "yawns": len(self.yawn_times),
            "eyes_closed_now": self.closed_since is not None,
            "total_blinks": self.total_blinks,
            "min_ear_ratio": self.min_ear_ratio,
        }
