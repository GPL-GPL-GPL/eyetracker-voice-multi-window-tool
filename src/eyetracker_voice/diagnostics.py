from __future__ import annotations

from importlib.util import find_spec
from dataclasses import asdict
from time import perf_counter
from typing import Any

from .config import AppConfig
from .gaze import FaceFeatureExtractor, default_face_landmarker_model_path
from .windows import WindowsController, virtual_screen_bounds


def package_status() -> dict[str, bool]:
    names = [
        "cv2",
        "mediapipe",
        "numpy",
        "pywinauto",
        "win32gui",
        "sounddevice",
        "faster_whisper",
        "ctranslate2",
        "keyboard",
        "joblib",
        "pyperclip",
        "sklearn",
    ]
    return {name: bool(find_spec(name)) for name in names}


def audio_devices() -> str:
    try:
        import sounddevice as sd

        return str(sd.query_devices())
    except Exception as exc:
        return f"audio device query failed: {exc}"


def cuda_status() -> dict[str, Any]:
    try:
        import ctranslate2

        return {
            "ctranslate2": ctranslate2.__version__,
            "cuda_devices": ctranslate2.get_cuda_device_count(),
        }
    except Exception as exc:
        return {"error": str(exc)}


def camera_probe(camera_index: int, data_dir, seconds: float = 2.0) -> dict[str, Any]:
    import cv2

    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        return {"ok": False, "error": f"could not open camera index {camera_index}"}

    extractor = FaceFeatureExtractor(default_face_landmarker_model_path(data_dir))
    started = perf_counter()
    frames = 0
    face_frames = 0
    last_size = None
    try:
        while perf_counter() - started < seconds:
            ok, frame = capture.read()
            if not ok:
                continue
            frames += 1
            last_size = frame.shape[:2]
            if extractor.extract(frame) is not None:
                face_frames += 1
    finally:
        extractor.close()
        capture.release()

    elapsed = max(perf_counter() - started, 1e-6)
    return {
        "ok": True,
        "fps": round(frames / elapsed, 1),
        "face_frame_rate": round(face_frames / max(frames, 1), 3),
        "frame_size": last_size,
    }


def run_diagnostics(config: AppConfig, include_camera: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "packages": package_status(),
        "cuda": cuda_status(),
        "screen": asdict(virtual_screen_bounds()),
        "audio_devices": audio_devices(),
        "paths": {
            "data_dir": str(config.data_dir),
            "dataset_dir": str(config.dataset_dir),
            "local_gaze_model": {
                "path": str(config.local_gaze_model_path),
                "exists": config.local_gaze_model_path.exists(),
                "size_bytes": config.local_gaze_model_path.stat().st_size if config.local_gaze_model_path.exists() else 0,
            },
            "face_landmarker_model": {
                "path": str(default_face_landmarker_model_path(config.data_dir)),
                "exists": default_face_landmarker_model_path(config.data_dir).exists(),
                "size_bytes": default_face_landmarker_model_path(config.data_dir).stat().st_size if default_face_landmarker_model_path(config.data_dir).exists() else 0,
            },
        },
    }
    try:
        controller = WindowsController()
        result["windows"] = [asdict(window) for window in controller.enumerate_windows()[:20]]
    except Exception as exc:
        result["windows_error"] = str(exc)
    if include_camera:
        try:
            result["camera"] = camera_probe(config.camera_index, config.data_dir)
        except Exception as exc:
            result["camera"] = {"ok": False, "error": str(exc)}
    return result
