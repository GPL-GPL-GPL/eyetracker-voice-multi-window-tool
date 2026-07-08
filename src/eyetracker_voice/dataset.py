from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import uuid

import numpy as np
from PIL import Image

from .gaze import FeatureEstimate
from .grid import GridSpec


@dataclass(slots=True)
class DatasetManifest:
    session_id: str
    created_at: str
    setup_name: str
    setup_notes: str
    screen_geometry: dict[str, int]
    grid: dict[str, Any]
    camera_index: int
    camera_frame_size: list[int] | None
    sample_goal_per_cell: int
    crop_sizes: dict[str, list[int]]
    privacy: dict[str, Any]


@dataclass(slots=True)
class DatasetSummary:
    session_id: str
    status: str
    setup_name: str
    sample_count: int
    counts_by_cell: dict[str, int]
    rejected_count: int
    rejection_reasons: dict[str, int]
    storage_bytes: int
    balance_ratio: float
    balanced_enough: bool
    session_path: Path
    summary_path: Path


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def crop_rgb(
    rgb: np.ndarray,
    bounds: tuple[int, int, int, int] | None,
    size: tuple[int, int],
) -> Image.Image | None:
    if bounds is None:
        return None
    left, top, right, bottom = bounds
    if right <= left or bottom <= top:
        return None
    image = Image.fromarray(rgb)
    crop = image.crop((left, top, right, bottom))
    return crop.resize(size, Image.Resampling.LANCZOS)


def image_quality(rgb: np.ndarray) -> dict[str, float]:
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(np.mean(gray) / 255.0),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def quality_rejection_reason(
    feature: FeatureEstimate,
    min_blur: float = 8.0,
    min_brightness: float = 0.10,
    max_brightness: float = 0.92,
    max_face_offset: float = 0.45,
) -> str | None:
    if feature.preview_rgb is None:
        return "no_preview_frame"
    if feature.face_bounds is None:
        return "no_face_bounds"
    if feature.left_eye_bounds is None or feature.right_eye_bounds is None:
        return "missing_eye_bounds"
    if feature.face_center_offset is None:
        return "no_face_center"
    x_offset, y_offset = feature.face_center_offset
    if abs(x_offset) > max_face_offset or abs(y_offset) > max_face_offset:
        return "face_not_centered"
    quality = image_quality(feature.preview_rgb)
    if quality["brightness"] < min_brightness:
        return "too_dark"
    if quality["brightness"] > max_brightness:
        return "too_bright"
    if quality["blur"] < min_blur:
        return "too_blurry"
    return None


def estimate_storage_bytes(
    sample_count: int,
    include_face_crop: bool = True,
    include_eye_crops: bool = True,
) -> int:
    per_sample = 2_000
    if include_face_crop:
        per_sample += 45_000
    if include_eye_crops:
        per_sample += 22_000
    return sample_count * per_sample


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def balance_ratio(counts_by_cell: dict[str, int]) -> float:
    counts = list(counts_by_cell.values())
    if not counts or max(counts) == 0:
        return 0.0
    return min(counts) / max(counts)


def balanced_enough(counts_by_cell: dict[str, int], minimum_ratio: float = 0.50) -> bool:
    return all(count > 0 for count in counts_by_cell.values()) and balance_ratio(counts_by_cell) >= minimum_ratio


class DatasetSessionWriter:
    def __init__(
        self,
        dataset_root: Path,
        grid: GridSpec,
        camera_index: int,
        sample_goal_per_cell: int,
        setup_name: str = "main_desk",
        setup_notes: str = "",
    ) -> None:
        self.session_id = f"{utc_stamp()}-{uuid.uuid4().hex[:8]}"
        self.grid = grid
        self.setup_name = setup_name
        self.setup_notes = setup_notes
        self.session_path = dataset_root / self.session_id
        self.crop_dir = self.session_path / "crops"
        self.manifest_path = self.session_path / "manifest.json"
        self.samples_path = self.session_path / "samples.jsonl"
        self.summary_path = self.session_path / "summary.json"
        self.sample_count = 0
        self.camera_frame_size: list[int] | None = None
        self.counts_by_cell = {str(index): 0 for index in range(grid.cell_count)}
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = DatasetManifest(
            session_id=self.session_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            setup_name=setup_name,
            setup_notes=setup_notes,
            screen_geometry={
                "left": grid.screen_left,
                "top": grid.screen_top,
                "right": grid.screen_left + grid.screen_width,
                "bottom": grid.screen_top + grid.screen_height,
                "width": grid.screen_width,
                "height": grid.screen_height,
            },
            grid=grid.to_dict(),
            camera_index=camera_index,
            camera_frame_size=None,
            sample_goal_per_cell=sample_goal_per_cell,
            crop_sizes={"face": [256, 256], "eye": [128, 80]},
            privacy={
                "stores_full_frames": False,
                "stores_audio": False,
                "stores_transcripts": False,
                "stores_screen_captures": False,
            },
        )
        self._write_manifest()

    def save_sample(
        self,
        feature: FeatureEstimate,
        cell_index: int,
        target_x: float,
        target_y: float,
        visit_id: str,
    ) -> dict[str, Any] | None:
        if feature.preview_rgb is None:
            return None
        self.record_camera_frame_size(feature)
        sample_id = f"{self.sample_count:06d}"
        crops = self._save_crops(sample_id, feature)
        quality = image_quality(feature.preview_rgb)
        record = {
            "sample_id": sample_id,
            "session_id": self.session_id,
            "setup_name": self.setup_name,
            "visit_id": visit_id,
            "target_cell": cell_index,
            "target_row": self.grid.row_col(cell_index)[0],
            "target_col": self.grid.row_col(cell_index)[1],
            "target_x": target_x,
            "target_y": target_y,
            "frame_width": feature.frame_width,
            "frame_height": feature.frame_height,
            "features": feature.features,
            "confidence": feature.confidence,
            "face_bounds": feature.face_bounds,
            "left_eye_bounds": feature.left_eye_bounds,
            "right_eye_bounds": feature.right_eye_bounds,
            "face_center_offset": feature.face_center_offset,
            "quality": quality,
            "crops": crops,
        }
        with self.samples_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=json_default, sort_keys=True) + "\n")
        self.sample_count += 1
        self.counts_by_cell[str(cell_index)] += 1
        return record

    def summary(
        self,
        rejected_count: int = 0,
        rejection_reasons: dict[str, int] | None = None,
        status: str = "completed",
    ) -> DatasetSummary:
        reasons = dict(rejection_reasons or {})
        ratio = balance_ratio(self.counts_by_cell)
        return DatasetSummary(
            session_id=self.session_id,
            status=status,
            setup_name=self.setup_name,
            sample_count=self.sample_count,
            counts_by_cell=dict(self.counts_by_cell),
            rejected_count=rejected_count,
            rejection_reasons=reasons,
            storage_bytes=directory_size_bytes(self.session_path),
            balance_ratio=ratio,
            balanced_enough=balanced_enough(self.counts_by_cell),
            session_path=self.session_path,
            summary_path=self.summary_path,
        )

    def write_summary(
        self,
        rejected_count: int = 0,
        rejection_reasons: dict[str, int] | None = None,
        status: str = "completed",
    ) -> DatasetSummary:
        summary = self.summary(rejected_count, rejection_reasons, status)
        payload = asdict(summary)
        payload["session_path"] = str(summary.session_path)
        payload["summary_path"] = str(summary.summary_path)
        self.summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return summary

    def _write_manifest(self) -> None:
        self.manifest_path.write_text(
            json.dumps(asdict(self.manifest), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def record_camera_frame_size(self, feature: FeatureEstimate) -> None:
        frame_size = [int(feature.frame_width), int(feature.frame_height)]
        if self.camera_frame_size == frame_size:
            return
        self.camera_frame_size = frame_size
        self.manifest.camera_frame_size = frame_size
        self._write_manifest()

    def _save_crops(self, sample_id: str, feature: FeatureEstimate) -> dict[str, str]:
        assert feature.preview_rgb is not None
        crops: dict[str, str] = {}
        crop_specs = {
            "face": (feature.face_bounds, (256, 256)),
            "left_eye": (feature.left_eye_bounds, (128, 80)),
            "right_eye": (feature.right_eye_bounds, (128, 80)),
        }
        for name, (bounds, size) in crop_specs.items():
            crop = crop_rgb(feature.preview_rgb, bounds, size)
            if crop is None:
                continue
            path = self.crop_dir / f"{sample_id}_{name}.jpg"
            crop.save(path, "JPEG", quality=90)
            crops[name] = str(path.relative_to(self.session_path))
        return crops


def iter_session_paths(dataset_root: Path) -> list[Path]:
    if not dataset_root.exists():
        return []
    return sorted(path for path in dataset_root.iterdir() if (path / "manifest.json").exists() and (path / "samples.jsonl").exists())


def load_manifest(session_path: Path) -> dict[str, Any]:
    return json.loads((session_path / "manifest.json").read_text(encoding="utf-8"))


def load_summary(session_path: Path) -> dict[str, Any] | None:
    path = session_path / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(dataset_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for session_path in iter_session_paths(dataset_root):
        manifest = load_manifest(session_path)
        setup_name = manifest.get("setup_name", "main_desk")
        setup_notes = manifest.get("setup_notes", "")
        with (session_path / "samples.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                record["session_path"] = str(session_path)
                record["grid"] = manifest["grid"]
                record["setup_name"] = record.get("setup_name", setup_name)
                record["setup_notes"] = setup_notes
                records.append(record)
    return records
