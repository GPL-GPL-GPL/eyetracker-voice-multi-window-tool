from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os


def default_data_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "EyeTrackerVoiceTool"
    return Path.home() / ".eyetracker_voice"


@dataclass(slots=True)
class HotkeyConfig:
    toggle_gaze_mode: str = "ctrl+alt+g"
    push_to_talk: str = "ctrl+alt+space"
    cancel: str = "esc"


@dataclass(slots=True)
class CalibrationThresholds:
    moderate_median_error_px: float = 200.0
    moderate_region_hit_rate: float = 0.70
    best_effort_median_error_px: float = 320.0
    best_effort_region_hit_rate: float = 0.50
    region_radius_px: float = 200.0


@dataclass(slots=True)
class AppConfig:
    data_dir: Path = field(default_factory=default_data_dir)
    camera_index: int = 0
    microphone_index: int | None = None
    whisper_model: str = "base.en"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"
    sample_rate: int = 16000
    snap_radius_px: int = 96
    clipboard_restore_delay_ms: int = 500
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    thresholds: CalibrationThresholds = field(default_factory=CalibrationThresholds)

    @property
    def calibration_path(self) -> Path:
        return self.data_dir / "calibration.json"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def local_gaze_model_path(self) -> Path:
        return self.model_dir / "local_gaze_model.joblib"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
