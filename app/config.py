"""
VISEUO settings in one place.

Change values here instead of hunting through the code.
"""
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"   # numbers-only session logs (press R)
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"

# --- Camera ---
CAMERA_INDEX = 0          # change to 1 if you use an external webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 30
USE_MJPG = True           # ask the webcam for its compressed format, which usually allows 30 FPS
SIDEBAR_WIDTH = 410       # info panel sits beside the video, so it never covers the face
MAX_EXPOSURE = -4         # locked exposure limit: 2^-4 = 1/16 s per frame, keeps at least 15 FPS
GAIN_STEP = 8             # how much one key press changes the camera gain

# --- Performance ---
# Posture changes slowly, so we only run the pose model on every Nth frame.
POSE_EVERY_N_FRAMES = 4

# --- Eyes and fatigue ---
EYE_WINDOW_SECONDS = 60       # blink rate and PERCLOS are measured over this window
EYE_CLOSED_THRESHOLD = 0.5    # blendshape eyeBlink score above this = eyes closed...
EAR_CLOSED_RATIO = 0.70       # ...AND EAR below 70% of your normal open-eye EAR
EAR_BASELINE_SECONDS = 30     # your open-eye EAR is learned from the last 30 s
MAX_BLINK_SECONDS = 0.5       # closures longer than this are not counted as blinks
YAWN_THRESHOLD = 0.6          # blendshape jawOpen score above this = mouth wide open
YAWN_MIN_SECONDS = 1.5        # mouth must stay wide open this long to count as a yawn
YAWN_WINDOW_SECONDS = 300     # yawns are counted over the last 5 minutes

# --- Heart rate (rPPG) ---
HR_WINDOW_SECONDS = 10        # heart rate is estimated from the last 10 s of video
HR_MIN_SECONDS = 6            # need at least this much signal before the first estimate
HR_UPDATE_SECONDS = 1.0       # recompute once per second
HR_RESAMPLE_HZ = 30           # frames arrive unevenly; we resample to a steady 30 Hz
HR_MIN_BPM = 42               # search range for the pulse
HR_MAX_BPM = 180
HR_SMOOTHING = 5              # median of the last 5 estimates, to avoid jumpy numbers
HR_SNR_GOOD_DB = 2.0          # signal quality labels (signal-to-noise ratio in dB)
HR_SNR_MIN_DB = -1.5          # below this we hide the number instead of guessing
HR_STABLE_COUNT = 3           # the last 3 estimates (3 s) must agree...
HR_STABLE_BPM = 8             # ...to within 8 bpm, or we treat the signal as noise

# --- Posture ---
POSTURE_CALIBRATION_SECONDS = 5   # sit upright for this long at start (or after pressing C)
MIN_SHOULDER_VISIBILITY = 0.5     # below this, shoulders are treated as not visible
SLOUCH_TOLERANCE = 0.08           # head can drop 8% (vs upright) before we call it slouching
CLOSE_TOLERANCE = 1.12            # shoulders 12% wider than upright = leaning into the screen
TILT_TOLERANCE_DEG = 6            # sideways lean allowed before we flag it
BAD_POSTURE_SCORE = 60            # score below this counts as bad posture
