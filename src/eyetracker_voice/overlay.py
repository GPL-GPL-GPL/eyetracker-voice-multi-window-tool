from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import tkinter as tk

from .ui_automation import SprayResult
from .windows import WindowInfo, virtual_screen_bounds


@dataclass(slots=True)
class OverlaySnapshot:
    armed: bool = False
    recording: bool = False
    gaze_x: float | None = None
    gaze_y: float | None = None
    confidence: float = 0.0
    fps: float = 0.0
    latency_ms: float = 0.0
    target_window: WindowInfo | None = None
    model_source: str = "-"
    target_cell: int | None = None
    spray: SprayResult | None = None
    status: str = "idle"
    preview_rgb: Any | None = None
    face_bounds: tuple[int, int, int, int] | None = None
    face_center_offset: tuple[float, float] | None = None


class Overlay:
    def __init__(self, snapshot_provider: Callable[[], OverlaySnapshot], tick: Callable[[], None]) -> None:
        self.snapshot_provider = snapshot_provider
        self.tick = tick
        bounds = virtual_screen_bounds()
        self.bounds = bounds
        self.root = tk.Tk()
        self.root.title("EyeTracker Voice Overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-transparentcolor", "magenta")
        except tk.TclError:
            self.root.attributes("-alpha", 0.92)
        self.root.geometry(f"{bounds.width}x{bounds.height}+{bounds.left}+{bounds.top}")
        self.canvas = tk.Canvas(self.root, bg="magenta", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._preview_image = None

    def run(self) -> None:
        self._draw_loop()
        self.root.mainloop()

    def close(self) -> None:
        self.root.after(0, self.root.destroy)

    def _draw_loop(self) -> None:
        self.tick()
        self.canvas.delete("all")
        snapshot = self.snapshot_provider()
        if snapshot.armed and snapshot.target_window:
            rect = snapshot.target_window.rect
            color = "#2de38a" if not snapshot.recording else "#ffcc33"
            self.canvas.create_rectangle(
                rect.left - self.bounds.left,
                rect.top - self.bounds.top,
                rect.right - self.bounds.left,
                rect.bottom - self.bounds.top,
                outline=color,
                width=4,
            )
            self.canvas.create_text(
                rect.left - self.bounds.left + 10,
                rect.top - self.bounds.top + 18,
                text=snapshot.target_window.title[:80],
                anchor="w",
                fill=color,
                font=("Segoe UI", 12, "bold"),
            )
        if snapshot.armed and snapshot.gaze_x is not None and snapshot.gaze_y is not None:
            x = snapshot.gaze_x - self.bounds.left
            y = snapshot.gaze_y - self.bounds.top
            self.canvas.create_oval(x - 8, y - 8, x + 8, y + 8, outline="#ffffff", width=2)
        if snapshot.spray and snapshot.spray.snapped:
            x = snapshot.spray.x - self.bounds.left
            y = snapshot.spray.y - self.bounds.top
            self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, outline="#41a7ff", width=3)
        self._draw_dashboard(snapshot)
        self.root.after(33, self._draw_loop)

    def _draw_dashboard(self, snapshot: OverlaySnapshot) -> None:
        lines = [
            f"gaze: {'armed' if snapshot.armed else 'off'}",
            f"recording: {snapshot.recording}",
            f"fps: {snapshot.fps:.1f}",
            f"confidence: {snapshot.confidence:.2f}",
            f"latency: {snapshot.latency_ms:.1f} ms",
            f"model: {snapshot.model_source} cell: {snapshot.target_cell if snapshot.target_cell is not None else '-'}",
            f"target: {(snapshot.target_window.title[:46] if snapshot.target_window else '-')}",
            f"snap: {snapshot.spray.distance_px:.1f}px" if snapshot.spray and snapshot.spray.snapped else "snap: -",
            f"face: {face_position_label(snapshot.face_center_offset)}",
            f"status: {snapshot.status}",
        ]
        width = 420
        preview_height = 180 if snapshot.preview_rgb is not None else 0
        height = 34 + len(lines) * 21 + preview_height
        self.canvas.create_rectangle(12, 12, 12 + width, 12 + height, fill="#101418", outline="#36424f", width=1)
        for index, line in enumerate(lines):
            self.canvas.create_text(24, 30 + index * 21, text=line, anchor="w", fill="#d8e2eb", font=("Consolas", 10))
        if snapshot.preview_rgb is not None:
            self._draw_preview(snapshot, 24, 30 + len(lines) * 21 + 10, 220, 165)

    def _draw_preview(self, snapshot: OverlaySnapshot, x: int, y: int, width: int, height: int) -> None:
        from PIL import Image, ImageDraw, ImageTk

        image = Image.fromarray(snapshot.preview_rgb)
        source_width, source_height = image.size
        image.thumbnail((width, height))
        draw = ImageDraw.Draw(image)
        draw.line((image.width / 2, 0, image.width / 2, image.height), fill="#41a7ff", width=1)
        draw.line((0, image.height / 2, image.width, image.height / 2), fill="#41a7ff", width=1)
        if snapshot.face_bounds:
            scale_x = image.width / max(source_width, 1)
            scale_y = image.height / max(source_height, 1)
            left, top, right, bottom = snapshot.face_bounds
            draw.rectangle(
                (left * scale_x, top * scale_y, right * scale_x, bottom * scale_y),
                outline="#2de38a",
                width=3,
            )
        self._preview_image = ImageTk.PhotoImage(image)
        self.canvas.create_image(x, y, anchor="nw", image=self._preview_image)
        self.canvas.create_rectangle(x - 1, y - 1, x + image.width + 1, y + image.height + 1, outline="#36424f", width=1)


def face_position_label(offset: tuple[float, float] | None) -> str:
    if offset is None:
        return "not detected"
    x_offset, y_offset = offset
    horizontal = "centered" if abs(x_offset) <= 0.16 else ("right of frame" if x_offset > 0 else "left of frame")
    vertical = "" if abs(y_offset) <= 0.18 else (" / low" if y_offset > 0 else " / high")
    return horizontal + vertical
