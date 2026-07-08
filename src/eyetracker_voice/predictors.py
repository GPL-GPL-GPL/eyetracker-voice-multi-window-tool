from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calibration import CalibrationModel
from .gaze import FeatureEstimate
from .grid import GridSpec
from .local_model import feature_vector_from_estimate, load_model_artifact


@dataclass(slots=True)
class PredictorOutput:
    x: float
    y: float
    confidence: float
    source: str
    cell_index: int | None = None


class LinearGazePredictor:
    def __init__(self, model: CalibrationModel) -> None:
        self.model = model

    def predict(self, feature: FeatureEstimate) -> PredictorOutput:
        x, y = self.model.predict(feature.features)
        clamped_x = max(float(self.model.screen_left), min(float(self.model.screen_left + self.model.screen_width - 1), x))
        clamped_y = max(float(self.model.screen_top), min(float(self.model.screen_top + self.model.screen_height - 1), y))
        return PredictorOutput(clamped_x, clamped_y, feature.confidence, "linear")


class LocalGridPredictor:
    def __init__(self, artifact: dict, history_size: int = 10) -> None:
        self.artifact = artifact
        self.estimator = artifact["estimator"]
        self.grid = GridSpec.from_dict(artifact["grid"])
        self.history: deque[np.ndarray] = deque(maxlen=history_size)

    @classmethod
    def load(cls, model_path: Path, allow_unapproved: bool = False) -> "LocalGridPredictor":
        artifact = load_model_artifact(model_path)
        if artifact.get("kind") != "local_grid_classifier":
            raise ValueError(f"unsupported local gaze model kind: {artifact.get('kind')}")
        if not artifact.get("approved") and not allow_unapproved:
            accuracy = artifact.get("test", {}).get("accuracy", 0.0)
            gate = artifact.get("gate_accuracy", 0.80)
            raise ValueError(f"local gaze model is not approved: test accuracy {accuracy:.3f}, gate {gate:.3f}")
        return cls(artifact)

    def predict(self, feature: FeatureEstimate) -> PredictorOutput:
        vector = np.asarray([feature_vector_from_estimate(feature)], dtype=np.float64)
        if hasattr(self.estimator, "predict_proba"):
            class_probs = self.estimator.predict_proba(vector)[0]
            classes = [int(item) for item in self.estimator.classes_]
            probabilities = np.zeros(self.grid.cell_count, dtype=np.float64)
            for class_index, probability in zip(classes, class_probs):
                if 0 <= class_index < self.grid.cell_count:
                    probabilities[class_index] = probability
        else:
            predicted = int(self.estimator.predict(vector)[0])
            probabilities = np.zeros(self.grid.cell_count, dtype=np.float64)
            probabilities[predicted] = 1.0
        self.history.append(probabilities)
        smoothed = np.mean(np.asarray(self.history), axis=0)
        cell_index = int(np.argmax(smoothed))
        confidence = float(smoothed[cell_index])
        x, y = self.grid.cell_center(cell_index)
        return PredictorOutput(x, y, confidence, "local", cell_index)
