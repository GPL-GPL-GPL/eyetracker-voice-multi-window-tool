from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from random import shuffle
from time import perf_counter
import tkinter as tk

from PIL import Image, ImageDraw, ImageTk

from .config import AppConfig
from .dataset import DatasetSessionWriter, quality_rejection_reason
from .gaze import CameraGazeTracker, FeatureEstimate
from .grid import GridSpec
from .metrics import MetricsLogger
from .overlay import face_position_label
from .windows import virtual_screen_bounds


@dataclass(slots=True)
class DataCollectionResult:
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
    session_path: str
    summary_path: str


class DataCollectionUi:
    def __init__(
        self,
        config: AppConfig,
        metrics: MetricsLogger,
        rows: int = 3,
        cols: int = 3,
        visits_per_cell: int = 20,
        dwell_seconds: float = 0.6,
        capture_seconds: float = 1.0,
        manual_confirm: bool = True,
        quality_gate: bool = True,
        setup_name: str = "main_desk",
        setup_notes: str = "",
    ) -> None:
        self.config = config
        self.metrics = metrics
        self.bounds = virtual_screen_bounds()
        self.grid = GridSpec.from_rect(rows, cols, self.bounds)
        self.visits_per_cell = visits_per_cell
        self.dwell_seconds = dwell_seconds
        self.capture_seconds = capture_seconds
        self.manual_confirm = manual_confirm
        self.quality_gate = quality_gate
        self.setup_name = setup_name
        self.setup_notes = setup_notes
        self.targets = [cell for cell in range(self.grid.cell_count) for _ in range(visits_per_cell)]
        shuffle(self.targets)
        self.target_index = 0
        self.phase_started_at = perf_counter()
        self.visit_id = self._visit_id()
        self.capture_requested_at: float | None = None
        self.tracker = CameraGazeTracker(config.camera_index, data_dir=config.data_dir)
        self.writer = DatasetSessionWriter(
            config.dataset_dir,
            self.grid,
            config.camera_index,
            visits_per_cell,
            setup_name,
            setup_notes,
        )
        self.root = tk.Tk()
        self.root.title("EyeTracker Voice Data Collection")
        self.root.attributes("-topmost", True)
        self.root.geometry(f"{self.bounds.width}x{self.bounds.height}+{self.bounds.left}+{self.bounds.top}")
        self.root.configure(bg="#101418")
        self.canvas = tk.Canvas(self.root, bg="#101418", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.preview_image = None
        self.latest_feature: FeatureEstimate | None = None
        self.result: DataCollectionResult | None = None
        self.accepted_count = 0
        self.rejected_count = 0
        self.rejection_reasons: Counter[str] = Counter()
        self.last_rejection_reason = "-"
        self.paused = False

    def run(self) -> DataCollectionResult:
        self.metrics.log(
            "data_collection_started",
            rows=self.grid.rows,
            cols=self.grid.cols,
            visits_per_cell=self.visits_per_cell,
            manual_confirm=self.manual_confirm,
            quality_gate=self.quality_gate,
            setup_name=self.setup_name,
        )
        self.root.bind("<Escape>", lambda _event: self._abort())
        self.root.bind("p", lambda _event: self._toggle_pause())
        self.root.bind("P", lambda _event: self._toggle_pause())
        self.root.bind("<space>", lambda _event: self._request_capture())
        self.root.bind("<Button-1>", lambda _event: self._request_capture())
        self.root.protocol("WM_DELETE_WINDOW", self._abort)
        self._loop()
        self.root.mainloop()
        self.tracker.close()
        if self.result is None:
            raise RuntimeError("data collection aborted")
        return self.result

    def _visit_id(self) -> str:
        return f"visit-{self.target_index:04d}"

    def _abort(self) -> None:
        summary = self.writer.write_summary(self.rejected_count, dict(self.rejection_reasons), "stopped")
        self.result = self._result_from_summary(summary)
        self.metrics.log(
            "data_collection_aborted",
            sample_count=self.writer.sample_count,
            rejected_count=self.rejected_count,
            balanced_enough=summary.balanced_enough,
        )
        self.root.destroy()

    def _request_capture(self) -> None:
        if not self.paused and self.capture_requested_at is None:
            self.capture_requested_at = perf_counter()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.capture_requested_at = None
        self.metrics.log("data_collection_pause_toggled", paused=self.paused, sample_count=self.writer.sample_count)

    def _loop(self) -> None:
        if self.target_index >= len(self.targets):
            self._finish()
            return
        cell_index = self.targets[self.target_index]
        target_x, target_y = self.grid.cell_center(cell_index)
        elapsed = perf_counter() - self.phase_started_at
        feature = self.tracker.next_feature()
        if feature is not None:
            self.latest_feature = feature
            self.writer.record_camera_frame_size(feature)
            if not self.paused and self._is_capturing(elapsed):
                reason = quality_rejection_reason(feature) if self.quality_gate else None
                if reason is None:
                    if self.writer.save_sample(feature, cell_index, target_x, target_y, self.visit_id):
                        self.accepted_count += 1
                        self.last_rejection_reason = "-"
                else:
                    self.rejected_count += 1
                    self.rejection_reasons[reason] += 1
                    self.last_rejection_reason = reason
        if not self.paused and self._target_complete(elapsed):
            self.target_index += 1
            self.phase_started_at = perf_counter()
            self.visit_id = self._visit_id()
            self.capture_requested_at = None
        self._draw(cell_index, target_x, target_y, elapsed)
        self.root.after(10, self._loop)

    def _is_capturing(self, elapsed: float) -> bool:
        if not self.manual_confirm:
            return self.dwell_seconds <= elapsed <= self.dwell_seconds + self.capture_seconds
        return self.capture_requested_at is not None and perf_counter() - self.capture_requested_at <= self.capture_seconds

    def _target_complete(self, elapsed: float) -> bool:
        if not self.manual_confirm:
            return elapsed > self.dwell_seconds + self.capture_seconds
        return self.capture_requested_at is not None and perf_counter() - self.capture_requested_at > self.capture_seconds

    def _draw(self, cell_index: int, target_x: float, target_y: float, elapsed: float) -> None:
        self.canvas.delete("all")
        self._draw_grid()
        x = target_x - self.bounds.left
        y = target_y - self.bounds.top
        capturing = self._is_capturing(elapsed)
        color = "#ffcc33" if capturing else "#2de38a"
        status_text = "CAPTURING" if capturing else ("PAUSED" if self.paused else "WAITING FOR SPACE/CLICK")
        self.canvas.create_oval(x - 24, y - 24, x + 24, y + 24, fill=color, outline="")
        self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill="#101418", outline="")
        self.canvas.create_text(x, y + 42, text=status_text, fill=color, font=("Segoe UI", 13, "bold"))
        self._draw_dashboard(cell_index, capturing, status_text)

    def _draw_grid(self) -> None:
        for col in range(1, self.grid.cols):
            x = int(self.bounds.width * col / self.grid.cols)
            self.canvas.create_line(x, 0, x, self.bounds.height, fill="#27313b", width=1)
        for row in range(1, self.grid.rows):
            y = int(self.bounds.height * row / self.grid.rows)
            self.canvas.create_line(0, y, self.bounds.width, y, fill="#27313b", width=1)

    def _draw_dashboard(self, cell_index: int, capturing: bool, status_text: str) -> None:
        feature = self.latest_feature
        lines = [
            f"collection: {self.target_index + 1}/{len(self.targets)}",
            f"setup: {self.setup_name}",
            f"state: {status_text}",
            f"paused: {self.paused}",
            f"cell: {cell_index}",
            f"capturing: {capturing}",
            f"accepted: {self.accepted_count}",
            f"rejected: {self.rejected_count} ({self.last_rejection_reason})",
            f"face: {face_position_label(feature.face_center_offset if feature else None)}",
            "Space/click: capture settled gaze",
            "P: pause/resume    Esc: stop session",
        ]
        width = 520
        height = 250
        self.canvas.create_rectangle(12, 12, 12 + width, 12 + height, fill="#101418", outline="#36424f", width=1)
        for index, line in enumerate(lines):
            self.canvas.create_text(24, 32 + index * 21, text=line, anchor="w", fill="#d8e2eb", font=("Consolas", 10))
        counts = "  ".join(f"cell {cell}: {self.writer.counts_by_cell[str(cell)]}" for cell in range(self.grid.cell_count))
        self.canvas.create_text(24, 206, text=counts, anchor="w", fill="#9fb0bf", font=("Consolas", 9))
        if feature and feature.preview_rgb is not None:
            self._draw_preview(feature, 320, 28, 180, 135)

    def _draw_preview(self, feature: FeatureEstimate, x: int, y: int, width: int, height: int) -> None:
        image = Image.fromarray(feature.preview_rgb)
        source_width, source_height = image.size
        image.thumbnail((width, height))
        draw = ImageDraw.Draw(image)
        draw.line((image.width / 2, 0, image.width / 2, image.height), fill="#41a7ff", width=1)
        draw.line((0, image.height / 2, image.width, image.height / 2), fill="#41a7ff", width=1)
        if feature.face_bounds:
            scale_x = image.width / max(source_width, 1)
            scale_y = image.height / max(source_height, 1)
            left, top, right, bottom = feature.face_bounds
            draw.rectangle((left * scale_x, top * scale_y, right * scale_x, bottom * scale_y), outline="#2de38a", width=3)
        self.preview_image = ImageTk.PhotoImage(image)
        self.canvas.create_image(x, y, anchor="nw", image=self.preview_image)

    def _finish(self) -> None:
        summary = self.writer.write_summary(self.rejected_count, dict(self.rejection_reasons), "completed")
        self.result = self._result_from_summary(summary)
        self.metrics.log("data_collection_completed", **asdict(self.result))
        self.root.destroy()

    def _result_from_summary(self, summary) -> DataCollectionResult:
        return DataCollectionResult(
            session_id=summary.session_id,
            status=summary.status,
            setup_name=summary.setup_name,
            sample_count=summary.sample_count,
            counts_by_cell=summary.counts_by_cell,
            rejected_count=summary.rejected_count,
            rejection_reasons=summary.rejection_reasons,
            storage_bytes=summary.storage_bytes,
            balance_ratio=summary.balance_ratio,
            balanced_enough=summary.balanced_enough,
            session_path=str(summary.session_path),
            summary_path=str(summary.summary_path),
        )
