"""
One shared MediaPipe pass per frame.

Runs the Face Landmarker (478 face points + 52 expression "blendshape" scores)
and the Pose Landmarker (33 body points) on each webcam frame. Every signal
module reads from the result of this one pass, so we never run the models twice.

The image itself is used only inside this function and is never stored.
"""
import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp

from app import config

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


@dataclass
class FrameLandmarks:
    """Everything the signal modules need from one frame (numbers only, no image)."""
    timestamp_ms: int
    face: list | None = None                         # 478 landmarks with .x .y .z (0-1)
    blendshapes: dict = field(default_factory=dict)  # e.g. {"eyeBlinkLeft": 0.03, ...}
    pose: list | None = None                         # 33 landmarks with .x .y .visibility
    face_ms: float = 0.0                             # time spent in each model (for tuning)
    pose_ms: float = 0.0


def _category_name(category) -> str:
    """Blendshape name; the attribute name differs slightly between MediaPipe versions."""
    return (getattr(category, "category_name", None)
            or getattr(category, "display_name", None)
            or "")


class LandmarkExtractor:
    def __init__(self):
        for path in (config.FACE_MODEL_PATH, config.POSE_MODEL_PATH):
            if not path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {path}\n"
                    "Run this first:  python scripts/download_models.py"
                )

        self._face = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.FACE_MODEL_PATH)),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        ))
        self._pose = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
        ))
        self._last_ts = -1
        self._frame_count = 0
        self._last_pose = None
        self._last_pose_ms = 0.0

    def _next_timestamp(self) -> int:
        """VIDEO mode needs timestamps (in ms) that always go up."""
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr) -> FrameLandmarks:
        ts = self._next_timestamp()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # OpenCV gives BGR, MediaPipe wants RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = FrameLandmarks(timestamp_ms=ts)

        t0 = time.perf_counter()
        face_result = self._face.detect_for_video(image, ts)
        result.face_ms = (time.perf_counter() - t0) * 1000
        if face_result.face_landmarks:
            result.face = face_result.face_landmarks[0]
            if face_result.face_blendshapes:
                result.blendshapes = {
                    _category_name(c): float(c.score)
                    for c in face_result.face_blendshapes[0]
                }

        # Pose: run every Nth frame, reuse the last result in between
        if self._frame_count % config.POSE_EVERY_N_FRAMES == 0:
            t0 = time.perf_counter()
            pose_result = self._pose.detect_for_video(image, ts)
            self._last_pose_ms = (time.perf_counter() - t0) * 1000
            self._last_pose = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
        result.pose_ms = self._last_pose_ms
        result.pose = self._last_pose

        self._frame_count += 1
        return result

    def close(self):
        self._face.close()
        self._pose.close()
