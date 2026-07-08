from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlretrieve

import numpy as np

from .calibration import CalibrationModel


@dataclass(slots=True)
class FeatureEstimate:
    features: list[float]
    confidence: float
    frame_width: int
    frame_height: int
    timestamp: float
    preview_rgb: Any | None = None
    face_bounds: tuple[int, int, int, int] | None = None
    left_eye_bounds: tuple[int, int, int, int] | None = None
    right_eye_bounds: tuple[int, int, int, int] | None = None
    face_center_offset: tuple[float, float] | None = None


@dataclass(slots=True)
class GazeEstimate:
    x: float
    y: float
    confidence: float
    timestamp: float
    latency_ms: float
    preview_rgb: Any | None = None
    face_bounds: tuple[int, int, int, int] | None = None
    left_eye_bounds: tuple[int, int, int, int] | None = None
    right_eye_bounds: tuple[int, int, int, int] | None = None
    face_center_offset: tuple[float, float] | None = None


FACE_LANDMARKER_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


def default_face_landmarker_model_path(data_dir: Path | None = None) -> Path:
    base = data_dir if data_dir else Path.home() / ".eyetracker_voice"
    return base / "models" / "face_landmarker.task"


def ensure_face_landmarker_model(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(FACE_LANDMARKER_MODEL_URL, path)
    return path


class FaceFeatureExtractor:
    def __init__(self, model_path: Path | None = None) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_asset_path = ensure_face_landmarker_model(model_path or default_face_landmarker_model_path())
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_asset_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def extract(self, bgr_frame: Any) -> FeatureEstimate | None:
        import cv2

        started = perf_counter()
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, int(started * 1000))
        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        frame_height, frame_width = bgr_frame.shape[:2]
        features = face_landmarks_to_features(landmarks)
        face_bounds = face_bounds_from_landmarks(landmarks, frame_width, frame_height)
        left_eye_bounds = expanded_bounds(bounds_for_landmark_indexes(landmarks, [33, 133, 159, 145, 153, 154, 155, 173], frame_width, frame_height), 2.2, frame_width, frame_height)
        right_eye_bounds = expanded_bounds(bounds_for_landmark_indexes(landmarks, [362, 263, 386, 374, 380, 381, 382, 398], frame_width, frame_height), 2.2, frame_width, frame_height)
        return FeatureEstimate(
            features=features,
            confidence=1.0,
            frame_width=frame_width,
            frame_height=frame_height,
            timestamp=started,
            preview_rgb=rgb_frame,
            face_bounds=face_bounds,
            left_eye_bounds=left_eye_bounds,
            right_eye_bounds=right_eye_bounds,
            face_center_offset=face_center_offset(face_bounds, frame_width, frame_height),
        )


def _point(landmarks: Any, index: int) -> np.ndarray:
    item = landmarks[index]
    return np.asarray([item.x, item.y, item.z], dtype=np.float64)


def _center(landmarks: Any, indexes: list[int]) -> np.ndarray:
    return np.mean([_point(landmarks, index) for index in indexes], axis=0)


def face_bounds_from_landmarks(landmarks: Any, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    return bounds_for_landmark_indexes(landmarks, list(range(len(landmarks))), frame_width, frame_height)


def bounds_for_landmark_indexes(
    landmarks: Any,
    indexes: list[int],
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    xs = [max(0.0, min(1.0, float(landmarks[index].x))) for index in indexes if index < len(landmarks)]
    ys = [max(0.0, min(1.0, float(landmarks[index].y))) for index in indexes if index < len(landmarks)]
    if not xs or not ys:
        return (0, 0, frame_width, frame_height)
    return (
        int(min(xs) * frame_width),
        int(min(ys) * frame_height),
        int(max(xs) * frame_width),
        int(max(ys) * frame_height),
    )


def expanded_bounds(
    bounds: tuple[int, int, int, int],
    scale: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = bounds
    width = max(1, right - left)
    height = max(1, bottom - top)
    center_x = left + width / 2.0
    center_y = top + height / 2.0
    new_width = width * scale
    new_height = height * scale
    return (
        int(max(0, center_x - new_width / 2.0)),
        int(max(0, center_y - new_height / 2.0)),
        int(min(frame_width, center_x + new_width / 2.0)),
        int(min(frame_height, center_y + new_height / 2.0)),
    )


def face_center_offset(
    face_bounds: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float]:
    left, top, right, bottom = face_bounds
    center_x = left + (right - left) / 2.0
    center_y = top + (bottom - top) / 2.0
    return (
        (center_x - frame_width / 2.0) / max(frame_width / 2.0, 1.0),
        (center_y - frame_height / 2.0) / max(frame_height / 2.0, 1.0),
    )


def _iris_ratio(iris: np.ndarray, outer: np.ndarray, inner: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> tuple[float, float]:
    width = max(float(abs(inner[0] - outer[0])), 1e-6)
    height = max(float(abs(bottom[1] - top[1])), 1e-6)
    return float((iris[0] - outer[0]) / width), float((iris[1] - top[1]) / height)


def face_landmarks_to_features(landmarks: Any) -> list[float]:
    nose = _point(landmarks, 1)
    forehead = _point(landmarks, 10)
    chin = _point(landmarks, 152)
    left_outer = _point(landmarks, 33)
    left_inner = _point(landmarks, 133)
    right_inner = _point(landmarks, 362)
    right_outer = _point(landmarks, 263)
    left_top = _point(landmarks, 159)
    left_bottom = _point(landmarks, 145)
    right_top = _point(landmarks, 386)
    right_bottom = _point(landmarks, 374)
    if len(landmarks) > 476:
        left_iris = _center(landmarks, [468, 469, 470, 471])
        right_iris = _center(landmarks, [473, 474, 475, 476])
    else:
        left_iris = (left_outer + left_inner) / 2.0
        right_iris = (right_outer + right_inner) / 2.0

    left_iris_x, left_iris_y = _iris_ratio(left_iris, left_outer, left_inner, left_top, left_bottom)
    right_iris_x, right_iris_y = _iris_ratio(right_iris, right_outer, right_inner, right_top, right_bottom)
    eye_center = (left_outer + left_inner + right_inner + right_outer) / 4.0
    face_height = max(float(abs(chin[1] - forehead[1])), 1e-6)
    face_width = max(float(abs(right_outer[0] - left_outer[0])), 1e-6)

    return [
        float(left_iris_x),
        float(left_iris_y),
        float(right_iris_x),
        float(right_iris_y),
        float(nose[0]),
        float(nose[1]),
        float((nose[0] - eye_center[0]) / face_width),
        float((nose[1] - eye_center[1]) / face_height),
        float(face_width),
        float(face_height),
    ]


class CameraGazeTracker:
    def __init__(self, camera_index: int, model: CalibrationModel | None = None, data_dir: Path | None = None) -> None:
        import cv2

        self.model = model
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self._capture.isOpened():
            self._capture.release()
            self._capture = cv2.VideoCapture(camera_index)
        if not self._capture.isOpened():
            raise RuntimeError(f"could not open camera index {camera_index}")
        self._extractor = FaceFeatureExtractor(default_face_landmarker_model_path(data_dir))

    def close(self) -> None:
        self._extractor.close()
        self._capture.release()

    def next_feature(self) -> FeatureEstimate | None:
        ok, frame = self._capture.read()
        if not ok:
            return None
        return self._extractor.extract(frame)

    def next_gaze(self) -> GazeEstimate | None:
        if self.model is None:
            raise RuntimeError("cannot produce gaze estimates without a calibration model")
        feature = self.next_feature()
        if feature is None:
            return None
        x, y = self.model.predict(feature.features)
        return GazeEstimate(
            x=max(float(self.model.screen_left), min(float(self.model.screen_left + self.model.screen_width - 1), x)),
            y=max(float(self.model.screen_top), min(float(self.model.screen_top + self.model.screen_height - 1), y)),
            confidence=feature.confidence,
            timestamp=feature.timestamp,
            latency_ms=(perf_counter() - feature.timestamp) * 1000.0,
            preview_rgb=feature.preview_rgb,
            face_bounds=feature.face_bounds,
            left_eye_bounds=feature.left_eye_bounds,
            right_eye_bounds=feature.right_eye_bounds,
            face_center_offset=feature.face_center_offset,
        )
