# EyeTracker Voice Multi-Window Tool

Windows-first prototype for gaze-assisted, push-to-talk dictation across many app windows.

The MVP flow is:

1. Run diagnostics to confirm camera, mic, display, CUDA, and visible windows.
2. Run calibration and only continue if gaze accuracy is at least best-effort.
3. Run the app, toggle gaze mode, look at a target input, hold push-to-talk, speak, release, and let the tool insert text without sending.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\eyetracker-voice diagnostics
.\.venv\Scripts\eyetracker-voice calibrate
.\.venv\Scripts\eyetracker-voice run
```

Default hotkeys:

- `Ctrl+Alt+G`: toggle gaze mode.
- Hold `Ctrl+Alt+Space`: record dictation for the current gaze target.
- `Esc`: cancel the active recording before insertion.

## Commands

```powershell
eyetracker-voice diagnostics
eyetracker-voice calibrate --camera-index 0
eyetracker-voice collect-data
eyetracker-voice collect-data --setup-name main_desk
eyetracker-voice train-model
eyetracker-voice evaluate-model
eyetracker-voice run
eyetracker-voice run --gaze-model local
```

Calibration writes a local model under `%LOCALAPPDATA%\EyeTrackerVoiceTool\calibration.json`.
Metrics are JSONL files under `%LOCALAPPDATA%\EyeTrackerVoiceTool\logs`. They intentionally store timings, scores, distances, and counts only. They do not store raw audio, video, screenshots, or transcript text.

## Current Boundaries

- This is an R&D prototype, not a polished background service.
- It focuses windows and inserts text only while gaze mode is armed and push-to-talk is used.
- Textbox spray snaps to nearby editable UI Automation controls. If no editable control is found within the snap radius, it clicks the gaze point as best effort.
- It does not press Enter or send messages.
- Webcam gaze may be good enough for windows before it is good enough for small text boxes. The calibration scorecard is the gate.

## Personalized Local Model

The local model path is for your webcam, desk, lighting, and posture. It learns screen regions first instead of exact cursor position.

Data collection stores only local face/eye crops, landmarks, labels, and metadata under `%LOCALAPPDATA%\EyeTrackerVoiceTool\datasets`. It does not store full webcam frames, screen captures, audio, transcripts, or app text by default.

The first useful gate is `3x3` screen-region classification at `80%+` session-held-out accuracy. Collection defaults to manual confirmation:

1. Keep your first serious sessions in one stable setup: normal coding posture, current monitor layout, current camera placement, normal chair position, and normal lighting.
2. Look at the green target dot and settle your eyes.
3. Press Space or click once.
4. The target turns yellow and captures a 1 second quality-gated burst.
5. The app automatically advances to the next randomized target.

Collector controls:

- `Space` or click: start a burst after your gaze is settled.
- `P`: pause or resume.
- `Esc`: stop the session and write the summary.

Each session manifest stores `setup_name` (default `main_desk`), optional setup notes, monitor geometry, grid geometry, camera index, camera frame size, and privacy flags. Each completed or stopped session also writes `summary.json` with samples per cell, accepted/rejected counts, rejection reasons, storage size, balance ratio, and whether the session is balanced enough to train from.

The model is still one general model. Evaluation reports overall accuracy, per-setup accuracy, per-session accuracy, per-cell accuracy, and the confusion matrix, so setup variation cannot quietly hide weak conditions.

```powershell
.\.venv\Scripts\eyetracker-voice collect-data
.\.venv\Scripts\eyetracker-voice collect-data --setup-name main_desk --setup-notes "normal coding posture, daytime light"
.\.venv\Scripts\eyetracker-voice train-model
.\.venv\Scripts\eyetracker-voice evaluate-model
.\.venv\Scripts\eyetracker-voice run --gaze-model local
```

If the saved local model does not pass the gate, `run --gaze-model local` falls back to the linear calibration model unless explicitly overridden for R&D.
