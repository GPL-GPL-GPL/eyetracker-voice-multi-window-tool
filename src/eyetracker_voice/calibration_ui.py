from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
import tkinter as tk

from .calibration import GazeSample, fit_calibration, score_calibration, split_train_validation
from .config import AppConfig
from .gaze import CameraGazeTracker
from .metrics import MetricsLogger
from .windows import virtual_screen_bounds


@dataclass(slots=True)
class CalibrationRunResult:
    status: str
    median_error_px: float
    p90_error_px: float
    region_hit_rate: float
    sample_count: int


class CalibrationUi:
    def __init__(self, config: AppConfig, metrics: MetricsLogger) -> None:
        self.config = config
        self.metrics = metrics
        self.bounds = virtual_screen_bounds()
        self.root = tk.Tk()
        self.root.title("EyeTracker Voice Calibration")
        self.root.attributes("-topmost", True)
        self.root.geometry(f"{self.bounds.width}x{self.bounds.height}+{self.bounds.left}+{self.bounds.top}")
        self.root.configure(bg="#101418")
        self.canvas = tk.Canvas(self.root, bg="#101418", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.samples: list[GazeSample] = []
        self.target_index = 0
        self.phase_started_at = perf_counter()
        self.tracker = CameraGazeTracker(config.camera_index, data_dir=config.data_dir)
        self.result: CalibrationRunResult | None = None
        margin_x = max(120, self.bounds.width // 10)
        margin_y = max(90, self.bounds.height // 10)
        self.targets = [
            (self.bounds.left + margin_x, self.bounds.top + margin_y),
            (self.bounds.left + self.bounds.width // 2, self.bounds.top + margin_y),
            (self.bounds.right - margin_x, self.bounds.top + margin_y),
            (self.bounds.left + margin_x, self.bounds.top + self.bounds.height // 2),
            (self.bounds.left + self.bounds.width // 2, self.bounds.top + self.bounds.height // 2),
            (self.bounds.right - margin_x, self.bounds.top + self.bounds.height // 2),
            (self.bounds.left + margin_x, self.bounds.bottom - margin_y),
            (self.bounds.left + self.bounds.width // 2, self.bounds.bottom - margin_y),
            (self.bounds.right - margin_x, self.bounds.bottom - margin_y),
            (self.bounds.left + self.bounds.width // 3, self.bounds.top + self.bounds.height // 3),
            (self.bounds.left + 2 * self.bounds.width // 3, self.bounds.top + 2 * self.bounds.height // 3),
        ]

    def run(self) -> CalibrationRunResult:
        self.metrics.log("calibration_started", targets=len(self.targets))
        self.root.bind("<Escape>", lambda _event: self._abort())
        self._loop()
        self.root.mainloop()
        self.tracker.close()
        if self.result is None:
            raise RuntimeError("calibration aborted")
        return self.result

    def _abort(self) -> None:
        self.metrics.log("calibration_aborted", sample_count=len(self.samples))
        self.root.destroy()

    def _loop(self) -> None:
        if self.target_index >= len(self.targets):
            self._finish()
            return
        target_x, target_y = self.targets[self.target_index]
        elapsed = perf_counter() - self.phase_started_at
        self._draw_target(target_x, target_y, elapsed)
        if elapsed > 0.8:
            feature = self.tracker.next_feature()
            if feature is not None:
                self.samples.append(GazeSample(feature.features, target_x, target_y, feature.confidence))
        if elapsed > 2.4:
            self.target_index += 1
            self.phase_started_at = perf_counter()
        self.root.after(16, self._loop)

    def _draw_target(self, x: int, y: int, elapsed: float) -> None:
        self.canvas.delete("all")
        local_x = x - self.bounds.left
        local_y = y - self.bounds.top
        self.canvas.create_oval(local_x - 18, local_y - 18, local_x + 18, local_y + 18, fill="#2de38a", outline="")
        self.canvas.create_oval(local_x - 5, local_y - 5, local_x + 5, local_y + 5, fill="#101418", outline="")
        self.canvas.create_text(
            self.bounds.width // 2,
            48,
            text=f"Look at the dot. Target {self.target_index + 1}/{len(self.targets)}  Samples: {len(self.samples)}",
            fill="#d8e2eb",
            font=("Segoe UI", 18, "bold"),
        )
        self.canvas.create_text(
            self.bounds.width // 2,
            84,
            text="Press Esc to abort.",
            fill="#9fb0bf",
            font=("Segoe UI", 12),
        )
        self.canvas.create_rectangle(0, self.bounds.height - 8, int(self.bounds.width * min(elapsed / 2.4, 1.0)), self.bounds.height, fill="#41a7ff", outline="")

    def _finish(self) -> None:
        if len(self.samples) < 10:
            self.metrics.log("calibration_failed", reason="too_few_samples", sample_count=len(self.samples))
            self.result = CalibrationRunResult("failed", float("inf"), float("inf"), 0.0, len(self.samples))
            self.root.destroy()
            return
        train, validation = split_train_validation(self.samples)
        model = fit_calibration(train, self.bounds.width, self.bounds.height, self.bounds.left, self.bounds.top)
        score = score_calibration(model, validation, self.config.thresholds.region_radius_px)
        model.score = score
        save_path = self.config.calibration_path
        saved_as_primary = True
        if score.status == "failed" and self.config.calibration_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            save_path = self.config.data_dir / f"calibration-rejected-{stamp}.json"
            saved_as_primary = False
        model.save(save_path)
        self.metrics.log(
            "calibration_completed",
            status=score.status,
            calibration_saved_as_primary=saved_as_primary,
            calibration_path=str(save_path),
            median_error_px=score.median_error_px,
            p90_error_px=score.p90_error_px,
            region_hit_rate=score.region_hit_rate,
            sample_count=score.sample_count,
        )
        self.result = CalibrationRunResult(
            status=score.status,
            median_error_px=score.median_error_px,
            p90_error_px=score.p90_error_px,
            region_hit_rate=score.region_hit_rate,
            sample_count=score.sample_count,
        )
        self.root.destroy()
