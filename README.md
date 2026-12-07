# VISEUO

A privacy-first desktop assistant that uses your laptop webcam to notice signs of stress and fatigue (heart rate, blinking, posture, facial tension) and nudges you to take a break. All processing happens on your own machine, and no video is ever saved.

**Status:** in progress (Phase 1, live signals)

## What works so far

- Live face tracking (478 landmarks + expression scores) and body pose with MediaPipe
- Blink rate, PERCLOS (percentage of time eyes are closed) and yawn detection
- Posture score with personal calibration: slouching, leaning into the screen, leaning sideways
- Heart rate from the face (rPPG, POS algorithm) with a signal-quality check and live pulse waveform

## Run it (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
python -m app.main
```

Sit upright for the first 5 seconds so posture can calibrate. Press **C** to recalibrate, **Q** to quit.

## Project structure

```
app/
  main.py               live loop: camera -> landmarks -> signals -> overlay
  config.py             all thresholds and settings
  vision/landmarks.py   one shared MediaPipe pass per frame
  signals/eyes.py       blinks, PERCLOS, yawns, eye aspect ratio
  signals/posture.py    calibrated posture score
  signals/heart.py      heart rate from skin colour changes (rPPG)
  ui/overlay.py         debug overlay
scripts/
  download_models.py    fetches the MediaPipe model files
```
