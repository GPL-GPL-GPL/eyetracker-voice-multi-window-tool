from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
import json

import numpy as np


@dataclass(slots=True)
class GazeSample:
    features: list[float]
    target_x: float
    target_y: float
    confidence: float = 1.0


@dataclass(slots=True)
class CalibrationScore:
    median_error_px: float
    p90_error_px: float
    mean_error_px: float
    region_hit_rate: float
    sample_count: int
    status: str


@dataclass(slots=True)
class CalibrationModel:
    coefficients: list[list[float]]
    feature_count: int
    screen_left: int
    screen_top: int
    screen_width: int
    screen_height: int
    created_at: str
    score: CalibrationScore | None = None

    def predict(self, features: Iterable[float]) -> tuple[float, float]:
        feature_array = np.asarray(list(features), dtype=np.float64)
        if feature_array.shape != (self.feature_count,):
            raise ValueError(f"expected {self.feature_count} features, got {feature_array.shape[0]}")
        design = np.concatenate(([1.0], feature_array))
        prediction = design @ np.asarray(self.coefficients, dtype=np.float64)
        return float(prediction[0]), float(prediction[1])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "coefficients": self.coefficients,
            "feature_count": self.feature_count,
            "screen_left": self.screen_left,
            "screen_top": self.screen_top,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "created_at": self.created_at,
            "score": asdict(self.score) if self.score else None,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CalibrationModel":
        payload = json.loads(path.read_text(encoding="utf-8"))
        score = CalibrationScore(**payload["score"]) if payload.get("score") else None
        return cls(
            coefficients=payload["coefficients"],
            feature_count=payload["feature_count"],
            screen_left=payload.get("screen_left", 0),
            screen_top=payload.get("screen_top", 0),
            screen_width=payload["screen_width"],
            screen_height=payload["screen_height"],
            created_at=payload["created_at"],
            score=score,
        )


def calibration_status(
    median_error_px: float,
    region_hit_rate: float,
    moderate_median_error_px: float = 200.0,
    moderate_region_hit_rate: float = 0.70,
    best_effort_median_error_px: float = 320.0,
    best_effort_region_hit_rate: float = 0.50,
) -> str:
    if median_error_px <= moderate_median_error_px and region_hit_rate >= moderate_region_hit_rate:
        return "moderate"
    if median_error_px <= best_effort_median_error_px and region_hit_rate >= best_effort_region_hit_rate:
        return "best_effort"
    return "failed"


def fit_calibration(
    samples: list[GazeSample],
    screen_width: int,
    screen_height: int,
    screen_left: int = 0,
    screen_top: int = 0,
    ridge: float = 1e-3,
) -> CalibrationModel:
    if len(samples) < 6:
        raise ValueError("calibration requires at least 6 samples")

    feature_count = len(samples[0].features)
    if any(len(sample.features) != feature_count for sample in samples):
        raise ValueError("all calibration samples must have the same feature length")

    x = np.asarray([[1.0, *sample.features] for sample in samples], dtype=np.float64)
    y = np.asarray([[sample.target_x, sample.target_y] for sample in samples], dtype=np.float64)
    regularizer = np.eye(x.shape[1], dtype=np.float64) * ridge
    regularizer[0, 0] = 0.0
    coefficients = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return CalibrationModel(
        coefficients=coefficients.tolist(),
        feature_count=feature_count,
        screen_left=screen_left,
        screen_top=screen_top,
        screen_width=screen_width,
        screen_height=screen_height,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def score_calibration(
    model: CalibrationModel,
    validation_samples: list[GazeSample],
    region_radius_px: float = 200.0,
) -> CalibrationScore:
    if not validation_samples:
        raise ValueError("validation requires at least one sample")

    errors = []
    for sample in validation_samples:
        predicted_x, predicted_y = model.predict(sample.features)
        errors.append(float(np.hypot(predicted_x - sample.target_x, predicted_y - sample.target_y)))

    error_array = np.asarray(errors, dtype=np.float64)
    median_error = float(np.median(error_array))
    hit_rate = float(np.mean(error_array <= region_radius_px))
    return CalibrationScore(
        median_error_px=median_error,
        p90_error_px=float(np.percentile(error_array, 90)),
        mean_error_px=float(np.mean(error_array)),
        region_hit_rate=hit_rate,
        sample_count=len(validation_samples),
        status=calibration_status(median_error, hit_rate),
    )


def split_train_validation(samples: list[GazeSample]) -> tuple[list[GazeSample], list[GazeSample]]:
    if len(samples) < 10:
        midpoint = max(1, len(samples) - 2)
        return samples[:midpoint], samples[midpoint:]
    train = [sample for index, sample in enumerate(samples) if index % 5 != 4]
    validation = [sample for index, sample in enumerate(samples) if index % 5 == 4]
    return train, validation
