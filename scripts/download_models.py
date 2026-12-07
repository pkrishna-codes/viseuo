"""
Downloads the MediaPipe model files VISEUO needs into the models/ folder.

Run once from the project folder:
    python scripts/download_models.py

The model files are a few MB each and are not stored on GitHub (see .gitignore),
so anyone who clones the repo runs this script once.
"""
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Each model has a main link and a backup link, tried in order.
MODELS = {
    "face_landmarker.task": [
        "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ],
    "pose_landmarker_lite.task": [
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    ],
}


def download(name, urls) -> bool:
    target = MODELS_DIR / name
    if target.exists() and target.stat().st_size > 0:
        print(f"  {name}: already downloaded")
        return True
    for url in urls:
        try:
            print(f"  {name}: downloading from {url.split('/')[2]} ...")
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
            print(f"  {name}: done ({target.stat().st_size / 1e6:.1f} MB)")
            return True
        except Exception as err:
            print(f"  {name}: failed ({err}), trying the next link")
    return False


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Saving models to {MODELS_DIR}")
    ok = all(download(name, urls) for name, urls in MODELS.items())
    if ok:
        print("All models ready.")
    else:
        print("Some downloads failed. Check your internet connection and run this again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
