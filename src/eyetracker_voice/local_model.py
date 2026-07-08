from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np

from .dataset import load_records
from .gaze import FeatureEstimate
from .grid import GridSpec


@dataclass(slots=True)
class SplitRecords:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]
    strategy: str


def normalized_bounds(bounds: list[int] | tuple[int, int, int, int] | None, frame_width: int, frame_height: int) -> list[float]:
    if bounds is None:
        return [0.0, 0.0, 0.0, 0.0]
    left, top, right, bottom = bounds
    return [
        float(left) / max(frame_width, 1),
        float(top) / max(frame_height, 1),
        float(right) / max(frame_width, 1),
        float(bottom) / max(frame_height, 1),
    ]


def feature_vector(
    features: list[float],
    face_center_offset: list[float] | tuple[float, float] | None,
    face_bounds: list[int] | tuple[int, int, int, int] | None,
    left_eye_bounds: list[int] | tuple[int, int, int, int] | None,
    right_eye_bounds: list[int] | tuple[int, int, int, int] | None,
    frame_width: int,
    frame_height: int,
) -> list[float]:
    offset = list(face_center_offset) if face_center_offset is not None else [0.0, 0.0]
    return [
        *[float(value) for value in features],
        *[float(value) for value in offset[:2]],
        *normalized_bounds(face_bounds, frame_width, frame_height),
        *normalized_bounds(left_eye_bounds, frame_width, frame_height),
        *normalized_bounds(right_eye_bounds, frame_width, frame_height),
    ]


def feature_vector_from_record(record: dict[str, Any]) -> list[float]:
    return feature_vector(
        record["features"],
        record.get("face_center_offset"),
        record.get("face_bounds"),
        record.get("left_eye_bounds"),
        record.get("right_eye_bounds"),
        int(record["frame_width"]),
        int(record["frame_height"]),
    )


def feature_vector_from_estimate(feature: FeatureEstimate) -> list[float]:
    return feature_vector(
        feature.features,
        feature.face_center_offset,
        feature.face_bounds,
        feature.left_eye_bounds,
        feature.right_eye_bounds,
        feature.frame_width,
        feature.frame_height,
    )


def split_records(records: list[dict[str, Any]]) -> SplitRecords:
    sessions = sorted({record["session_id"] for record in records})
    if len(sessions) >= 3:
        validation_session = sessions[-2]
        test_session = sessions[-1]
        return SplitRecords(
            train=[record for record in records if record["session_id"] not in {validation_session, test_session}],
            validation=[record for record in records if record["session_id"] == validation_session],
            test=[record for record in records if record["session_id"] == test_session],
            strategy="session_held_out",
        )
    if len(sessions) == 2:
        return SplitRecords(
            train=[record for record in records if record["session_id"] == sessions[0]],
            validation=[record for record in records if record["session_id"] == sessions[1]],
            test=[record for record in records if record["session_id"] == sessions[1]],
            strategy="two_session_holdout",
        )

    visits = sorted({record["visit_id"] for record in records})
    if len(visits) < 3:
        midpoint = max(1, len(records) // 2)
        return SplitRecords(records[:midpoint], records[midpoint:], records[midpoint:], "small_dataset_half_split")
    validation_cut = max(1, int(len(visits) * 0.70))
    test_cut = max(validation_cut + 1, int(len(visits) * 0.85))
    train_visits = set(visits[:validation_cut])
    validation_visits = set(visits[validation_cut:test_cut])
    test_visits = set(visits[test_cut:])
    if not test_visits:
        test_visits = validation_visits
    return SplitRecords(
        train=[record for record in records if record["visit_id"] in train_visits],
        validation=[record for record in records if record["visit_id"] in validation_visits],
        test=[record for record in records if record["visit_id"] in test_visits],
        strategy="visit_held_out_single_session",
    )


def records_to_xy(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray([feature_vector_from_record(record) for record in records], dtype=np.float64)
    y = np.asarray([int(record["target_cell"]) for record in records], dtype=np.int64)
    return x, y


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, cell_count: int) -> list[list[int]]:
    matrix = np.zeros((cell_count, cell_count), dtype=np.int64)
    for expected, predicted in zip(y_true, y_pred):
        matrix[int(expected), int(predicted)] += 1
    return matrix.tolist()


def per_cell_accuracy(y_true: np.ndarray, y_pred: np.ndarray, cell_count: int) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for cell in range(cell_count):
        mask = y_true == cell
        result[str(cell)] = None if not np.any(mask) else float(np.mean(y_pred[mask] == y_true[mask]))
    return result


def evaluate_estimator(estimator: Any, records: list[dict[str, Any]], grid: GridSpec) -> dict[str, Any]:
    if not records:
        return {"accuracy": 0.0, "sample_count": 0, "confusion_matrix": [], "per_cell_accuracy": {}}
    x, y = records_to_xy(records)
    predictions = estimator.predict(x)
    return {
        "accuracy": accuracy(y, predictions),
        "sample_count": int(len(records)),
        "class_counts": {str(key): int(value) for key, value in Counter(y.tolist()).items()},
        "confusion_matrix": confusion_matrix(y, predictions, grid.cell_count),
        "per_cell_accuracy": per_cell_accuracy(y, predictions, grid.cell_count),
    }


def evaluate_by_group(estimator: Any, records: list[dict[str, Any]], grid: GridSpec, field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get(field, "unknown")), []).append(record)
    return {
        name: evaluate_estimator(estimator, group_records, grid)
        for name, group_records in sorted(groups.items())
    }


def train_local_model(
    dataset_root: Path,
    model_path: Path,
    gate_accuracy: float = 0.80,
) -> dict[str, Any]:
    from joblib import dump
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    records = load_records(dataset_root)
    if len(records) < 20:
        raise ValueError("need at least 20 samples to train a local gaze model")
    grid = GridSpec.from_dict(records[0]["grid"])
    labels = {int(record["target_cell"]) for record in records}
    if len(labels) < 2:
        raise ValueError("need samples from at least two grid cells")

    splits = split_records(records)
    if not splits.train or not splits.validation or not splits.test:
        raise ValueError("dataset split produced an empty train, validation, or test set")
    x_train, y_train = records_to_xy(splits.train)
    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=7, class_weight="balanced_subsample"),
    }
    candidate_scores: dict[str, dict[str, Any]] = {}
    for name, estimator in candidates.items():
        estimator.fit(x_train, y_train)
        candidate_scores[name] = evaluate_estimator(estimator, splits.validation, grid)

    best_name = max(candidate_scores, key=lambda name: candidate_scores[name]["accuracy"])
    best_estimator = candidates[best_name]
    validation = candidate_scores[best_name]
    test = evaluate_estimator(best_estimator, splits.test, grid)
    approved = test["accuracy"] >= gate_accuracy
    dataset_evaluation = {
        "overall": evaluate_estimator(best_estimator, records, grid),
        "by_setup": evaluate_by_group(best_estimator, records, grid, "setup_name"),
        "by_session": evaluate_by_group(best_estimator, records, grid, "session_id"),
    }
    artifact = {
        "kind": "local_grid_classifier",
        "version": 1,
        "grid": grid.to_dict(),
        "estimator": best_estimator,
        "best_model": best_name,
        "candidate_validation": candidate_scores,
        "validation": validation,
        "test": test,
        "test_by_setup": evaluate_by_group(best_estimator, splits.test, grid, "setup_name"),
        "test_by_session": evaluate_by_group(best_estimator, splits.test, grid, "session_id"),
        "dataset_evaluation": dataset_evaluation,
        "approved": approved,
        "gate_accuracy": gate_accuracy,
        "split_strategy": splits.strategy,
        "train_sample_count": len(splits.train),
        "feature_count": x_train.shape[1],
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(artifact, model_path)
    return model_report(artifact, model_path)


def load_model_artifact(model_path: Path) -> dict[str, Any]:
    from joblib import load

    return load(model_path)


def evaluate_local_model(dataset_root: Path, model_path: Path) -> dict[str, Any]:
    artifact = load_model_artifact(model_path)
    records = load_records(dataset_root)
    grid = GridSpec.from_dict(artifact["grid"])
    splits = split_records(records)
    estimator = artifact["estimator"]
    report = model_report(artifact, model_path)
    report["current_dataset"] = {
        "split_strategy": splits.strategy,
        "overall": evaluate_estimator(estimator, records, grid),
        "by_setup": evaluate_by_group(estimator, records, grid, "setup_name"),
        "by_session": evaluate_by_group(estimator, records, grid, "session_id"),
        "train": evaluate_estimator(estimator, splits.train, grid),
        "validation": evaluate_estimator(estimator, splits.validation, grid),
        "test": evaluate_estimator(estimator, splits.test, grid),
    }
    return report


def model_report(artifact: dict[str, Any], model_path: Path) -> dict[str, Any]:
    return {
        "model_path": str(model_path),
        "kind": artifact["kind"],
        "best_model": artifact["best_model"],
        "approved": bool(artifact["approved"]),
        "gate_accuracy": float(artifact["gate_accuracy"]),
        "split_strategy": artifact["split_strategy"],
        "train_sample_count": int(artifact["train_sample_count"]),
        "feature_count": int(artifact["feature_count"]),
        "validation": artifact["validation"],
        "test": artifact["test"],
        "test_by_setup": artifact.get("test_by_setup", {}),
        "test_by_session": artifact.get("test_by_session", {}),
        "dataset_evaluation": artifact.get("dataset_evaluation", {}),
        "candidate_validation": artifact["candidate_validation"],
    }


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
