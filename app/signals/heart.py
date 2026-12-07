"""
Heart rate from the webcam (rPPG: remote photoplethysmography).

Each heartbeat pushes a little more blood into the skin, which changes its
colour very slightly. A camera can pick this up if we average many skin pixels.

Pipeline, once per second:
  1. Every frame: average the R, G, B values of the skin on the forehead and
     both cheeks (regions found with the face landmarks; hair and shadows are
     removed with a skin-colour mask).
  2. Keep the last 10 s and resample it to a steady 30 Hz.
  3. POS algorithm (Wang et al., 2017, "Algorithmic Principles of Remote PPG"):
     combines the three colour channels so the pulse is kept and changes in
     brightness and motion largely cancel out.
  4. FFT: the strongest frequency between 42 and 180 bpm is the heart rate.
  5. Signal quality: the peak must be stronger than the rest of the spectrum
     (SNR) AND the last 3 estimates must agree with each other (a real pulse is
     steady; noise jumps around). If either fails we show nothing rather than
     a made-up number.
"""
import statistics
from collections import deque

import cv2
import numpy as np

from app import config

# Face landmark indices outlining each skin region (MediaPipe 478-point mesh)
FOREHEAD = (108, 151, 337, 336, 9, 107)   # lower forehead, just above the eyebrows (less hair)
LEFT_CHEEK = (50, 101, 118, 117, 123, 147, 187, 205, 36)
RIGHT_CHEEK = (280, 330, 347, 346, 352, 376, 411, 425, 266)
REGIONS = (FOREHEAD, LEFT_CHEEK, RIGHT_CHEEK)

# Typical skin range in YCrCb colour space; removes hair, eyebrows, dark shadows
SKIN_LOW = np.array((40, 133, 77), np.uint8)   # Y >= 40 also drops very dark pixels
SKIN_HIGH = np.array((255, 173, 127), np.uint8)
MIN_SKIN_PIXELS = 300
ERODE_KERNEL = np.ones((5, 5), np.uint8)


def region_polygons(face, frame_w, frame_h):
    """Convex outlines (in pixels) of the forehead and cheek regions."""
    polys = []
    for idx in REGIONS:
        pts = np.array([[face[i].x * frame_w, face[i].y * frame_h] for i in idx], np.int32)
        polys.append(cv2.convexHull(pts))
    return polys


class RegionStabilizer:
    """
    Keeps the skin regions steady from frame to frame.

    Face landmarks jitter by a pixel or two even when you sit still. That makes
    the regions wobble, and the pixels entering and leaving their edges add
    noise that is stronger than the pulse itself. We smooth the landmark
    positions over time, and jump straight to the new position only when the
    head really moves.
    """
    def __init__(self, alpha=0.2, jump_px=6.0):
        self.alpha = alpha          # 0.2 = each frame moves the region 20% toward the new position
        self.jump_px = jump_px      # a real head movement: follow it immediately
        self.points = None

    def update(self, face, frame_w, frame_h):
        raw = [np.array([[face[i].x * frame_w, face[i].y * frame_h] for i in idx], float)
               for idx in REGIONS]
        if self.points is None:
            self.points = raw
        else:
            shift = np.mean([np.linalg.norm(r - p, axis=1).mean() for r, p in zip(raw, self.points)])
            if shift > self.jump_px:
                self.points = raw
            else:
                self.points = [p + self.alpha * (r - p) for r, p in zip(raw, self.points)]
        return [cv2.convexHull(np.round(p).astype(np.int32)) for p in self.points]

    def reset(self):
        self.points = None


def region_means(frame_bgr, polys):
    """Average (R, G, B) of the skin in EACH region separately (for recordings/analysis)."""
    return [mean_skin_rgb(frame_bgr, [p], min_pixels=50) for p in polys]


def mean_skin_rgb(frame_bgr, polys, min_pixels=MIN_SKIN_PIXELS):
    """Average (R, G, B) of the skin pixels inside the regions, or None if too few."""
    h, w = frame_bgr.shape[:2]
    all_pts = np.vstack(polys).reshape(-1, 2)
    x0, y0 = np.clip(all_pts.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(all_pts.max(axis=0) + 1, 1, [w, h])
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None

    crop = frame_bgr[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    for p in polys:
        cv2.fillConvexPoly(mask, p - np.array([x0, y0]), 255)
    # Trim 2-3 px off the region edges: edge pixels flicker in and out and add noise
    mask = cv2.erode(mask, ERODE_KERNEL)
    skin = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb), SKIN_LOW, SKIN_HIGH)
    mask = cv2.bitwise_and(mask, skin)

    if cv2.countNonZero(mask) < min_pixels:
        return None
    b, g, r, _ = cv2.mean(crop, mask=mask)
    return r, g, b


def pos_signal(rgb, fs):
    """POS algorithm. rgb: array (N, 3) of R, G, B means at a steady rate fs."""
    n = len(rgb)
    win = int(1.6 * fs)                     # 1.6 s sliding window, as in the paper
    out = np.zeros(n)
    count = np.zeros(n)                      # how many windows cover each sample
    proj = np.array([[0, 1, -1], [-2, 1, 1]], dtype=float)
    for end in range(win, n + 1):
        block = rgb[end - win:end]
        mean = block.mean(axis=0)
        if np.any(mean <= 0):
            continue
        s = (block / mean) @ proj.T          # two colour-difference signals
        std1, std2 = s[:, 0].std(), s[:, 1].std()
        h = s[:, 0] + (std1 / std2 if std2 > 0 else 0.0) * s[:, 1]
        out[end - win:end] += h - h.mean()   # overlap-add
        count[end - win:end] += 1
    # The newest and oldest samples are covered by fewer windows; average them
    # fairly so the live wave doesn't fade out at the right-hand edge.
    return np.divide(out, count, out=np.zeros(n), where=count > 0)


def estimate_bpm(times, rgb, fs=None):
    """Heart rate (bpm), SNR (dB) and a band-passed pulse wave from raw samples."""
    fs = fs or config.HR_RESAMPLE_HZ
    times = np.asarray(times, float)
    rgb = np.asarray(rgb, float)
    t_even = np.arange(times[0], times[-1], 1.0 / fs)
    if len(t_even) < 2 * fs:
        return None, None, None
    rgb_even = np.column_stack([np.interp(t_even, times, rgb[:, k]) for k in range(3)])

    pulse = pos_signal(rgb_even, fs)
    pulse = pulse - pulse.mean()

    # Spectrum with zero padding for finer frequency steps
    n_fft = 1 << int(np.ceil(np.log2(len(pulse) * 8)))
    spectrum = np.abs(np.fft.rfft(pulse * np.hanning(len(pulse)), n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)

    lo, hi = config.HR_MIN_BPM / 60, config.HR_MAX_BPM / 60
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any() or spectrum[band].sum() == 0:
        return None, None, None
    peak = int(np.argmax(np.where(band, spectrum, 0)))
    f0 = freqs[peak]

    # SNR: power at the peak and its first harmonic vs. the rest of 0.5-4 Hz
    wide = (freqs >= 0.5) & (freqs <= 4.0)
    # (a 10 s window blurs the peak over about +/-0.2 Hz, so the signal bands are that wide)
    signal_bins = wide & ((np.abs(freqs - f0) <= 0.2) | (np.abs(freqs - 2 * f0) <= 0.3))
    noise = spectrum[wide & ~signal_bins].sum()
    snr_db = 10 * np.log10(spectrum[signal_bins].sum() / noise) if noise > 0 else 0.0

    # Pulse wave for display: keep only the heart-rate band
    full = np.fft.rfft(pulse)
    full_f = np.fft.rfftfreq(len(pulse), 1.0 / fs)
    full[(full_f < lo) | (full_f > hi)] = 0
    wave = np.fft.irfft(full, len(pulse))

    return f0 * 60, snr_db, wave


class HeartRateMonitor:
    def __init__(self):
        self.times = deque()
        self.rgb = deque()
        self.history = deque(maxlen=config.HR_SMOOTHING)
        self.recent_raw = deque(maxlen=config.HR_STABLE_COUNT)
        self.stable = False
        self.last_estimate = None
        self.last_face_time = None
        self.bpm = None
        self.snr_db = None
        self.wave = None
        self.last_rgb = None
        self.last_polys = None
        self.stabilizer = RegionStabilizer()

    def reset(self):
        self.__init__()

    def update(self, now, frame_bgr, face) -> dict:
        if face is None:
            self.last_rgb = None
            self.last_polys = None
            # Face lost for more than 2 s: start again, old samples no longer line up
            if self.last_face_time is not None and now - self.last_face_time > 2.0:
                self.reset()
            return self.metrics(now)
        self.last_face_time = now

        h, w = frame_bgr.shape[:2]
        polys = self.stabilizer.update(face, w, h)
        value = mean_skin_rgb(frame_bgr, polys)
        self.last_rgb = value
        self.last_polys = polys
        if value is not None:
            self.times.append(now)
            self.rgb.append(value)
        while self.times and self.times[0] < now - config.HR_WINDOW_SECONDS:
            self.times.popleft()
            self.rgb.popleft()

        have = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        due = self.last_estimate is None or now - self.last_estimate >= config.HR_UPDATE_SECONDS
        if have >= config.HR_MIN_SECONDS and due:
            self.last_estimate = now
            bpm, snr, wave = estimate_bpm(list(self.times), list(self.rgb))
            self.snr_db, self.wave = snr, wave
            if bpm is not None:
                self.recent_raw.append(bpm)
                self.stable = (len(self.recent_raw) == self.recent_raw.maxlen and
                               max(self.recent_raw) - min(self.recent_raw) <= config.HR_STABLE_BPM)
                if self.stable and snr >= config.HR_SNR_MIN_DB:
                    self.history.append(bpm)
        return self.metrics(now)

    def metrics(self, now) -> dict:
        have = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        bpm = statistics.median(self.history) if self.history else None
        if self.snr_db is None:
            quality = None
        elif not self.stable or self.snr_db < config.HR_SNR_MIN_DB:
            quality = "poor"
        elif self.snr_db >= config.HR_SNR_GOOD_DB:
            quality = "good"
        else:
            quality = "fair"
        if quality == "poor":
            bpm = None   # don't show a number we don't trust
        return {
            "bpm": bpm,
            "snr_db": self.snr_db,
            "quality": quality,
            "seconds_collected": have,
            "warming_up": have < config.HR_MIN_SECONDS,
            "wave": self.wave,
        }
