from __future__ import annotations

from dataclasses import replace
import os
from threading import Lock, Thread
from time import perf_counter, sleep

from .audio import AudioRecorder, LocalTranscriber, paste_text
from .config import AppConfig
from .gaze import CameraGazeTracker
from .metrics import MetricsLogger
from .overlay import Overlay, OverlaySnapshot
from .predictors import PredictorOutput
from .ui_automation import SprayResult, UiAutomationController, resolve_spray_target
from .windows import WindowFilter, WindowInfo, WindowsController


class WorkflowApp:
    def __init__(self, config: AppConfig, predictor, metrics: MetricsLogger) -> None:
        self.config = config
        self.predictor = predictor
        self.metrics = metrics
        self.windows = WindowsController(WindowFilter(ignored_process_ids={os.getpid()}))
        self.uia = UiAutomationController()
        self.gaze = CameraGazeTracker(config.camera_index, data_dir=config.data_dir)
        self.recorder = AudioRecorder(config.sample_rate, config.microphone_index)
        self.transcriber = LocalTranscriber(config.whisper_model, config.whisper_device, config.whisper_compute_type)
        self._lock = Lock()
        self._snapshot = OverlaySnapshot()
        self._latest_prediction: PredictorOutput | None = None
        self._latest_window: WindowInfo | None = None
        self._latest_spray: SprayResult | None = None
        self._armed = False
        self._recording = False
        self._cancelled = False
        self._running = True
        self._last_gaze_count = 0
        self._last_fps_at = perf_counter()
        self._gaze_count = 0

    def run(self) -> None:
        import keyboard

        keyboard.add_hotkey(self.config.hotkeys.toggle_gaze_mode, self.toggle_armed)
        keyboard.add_hotkey(self.config.hotkeys.push_to_talk, self.start_recording, suppress=False)
        keyboard.add_hotkey(self.config.hotkeys.push_to_talk, self.stop_recording, suppress=False, trigger_on_release=True)
        keyboard.add_hotkey(self.config.hotkeys.cancel, self.cancel_recording)

        Thread(target=self._gaze_loop, name="gaze-loop", daemon=True).start()
        overlay = Overlay(self.snapshot, self._overlay_tick)
        self.metrics.log("app_started")
        try:
            overlay.run()
        finally:
            self._running = False
            self.gaze.close()
            keyboard.unhook_all()
            self.metrics.log("app_stopped")

    def toggle_armed(self) -> None:
        with self._lock:
            self._armed = not self._armed
            armed = self._armed
            self._snapshot = replace(self._snapshot, armed=armed, status="armed" if armed else "idle")
        self.metrics.log("gaze_mode_toggled", armed=armed)

    def cancel_recording(self) -> None:
        with self._lock:
            self._cancelled = True
            self._snapshot = replace(self._snapshot, status="cancelled")
        self.metrics.log("recording_cancelled")

    def start_recording(self) -> None:
        with self._lock:
            if not self._armed or self._recording:
                return
            prediction = self._latest_prediction
            target = self._latest_window
            self._recording = True
            self._cancelled = False
            self._snapshot = replace(self._snapshot, recording=True, status="recording")

        if prediction is None or target is None:
            self._finish_without_recording("no_target")
            return

        try:
            self.recorder.start()
        except Exception as exc:
            self.metrics.log("recording_start_failed", error=str(exc))
            self._finish_without_recording("recording_start_failed")
            return

        Thread(target=self._start_recording_worker, args=(prediction, target), daemon=True).start()

    def _start_recording_worker(self, prediction: PredictorOutput, target: WindowInfo) -> None:
        try:
            self.windows.focus_window(target.handle)
            controls = self.uia.editable_controls_for_window(target.handle)
            spray = resolve_spray_target(prediction.x, prediction.y, controls, self.config.snap_radius_px)
            self.windows.click(spray.x, spray.y)
            with self._lock:
                self._latest_spray = spray
                self._snapshot = replace(self._snapshot, spray=spray)
            self.metrics.log(
                "recording_started",
                window_title_chars=len(target.title),
                window_handle=target.handle,
                gaze_x=round(prediction.x, 1),
                gaze_y=round(prediction.y, 1),
                model_source=prediction.source,
                target_cell=prediction.cell_index,
                snapped=spray.snapped,
                snap_distance_px=spray.distance_px,
            )
        except Exception as exc:
            try:
                self.recorder.stop()
            except Exception:
                pass
            self.metrics.log("recording_start_failed", error=str(exc))
            self._finish_without_recording("recording_start_failed")

    def stop_recording(self) -> None:
        with self._lock:
            if not self._recording:
                return
            cancelled = self._cancelled
            self._recording = False
            self._snapshot = replace(self._snapshot, recording=False, status="transcribing" if not cancelled else "cancelled")
        Thread(target=self._stop_recording_worker, args=(cancelled,), daemon=True).start()

    def _stop_recording_worker(self, cancelled: bool) -> None:
        try:
            recording = self.recorder.stop()
        except Exception as exc:
            self.metrics.log("recording_stop_failed", error=str(exc))
            return
        if cancelled:
            self.metrics.log("recording_discarded", audio_duration_ms=recording.duration_ms)
            return
        try:
            result = self.transcriber.transcribe(recording)
            if result.text:
                paste_text(result.text, self.config.clipboard_restore_delay_ms)
            with self._lock:
                self._snapshot = replace(self._snapshot, status="inserted" if result.text else "empty_transcript")
            self.metrics.log(
                "transcription_inserted",
                audio_duration_ms=result.audio_duration_ms,
                transcription_duration_ms=result.duration_ms,
                inserted_chars=len(result.text),
            )
        except Exception as exc:
            with self._lock:
                self._snapshot = replace(self._snapshot, status="transcription_failed")
            self.metrics.log("transcription_failed", error=str(exc))

    def _finish_without_recording(self, reason: str) -> None:
        with self._lock:
            self._recording = False
            self._snapshot = replace(self._snapshot, recording=False, status=reason)
        self.metrics.log("recording_not_started", reason=reason)

    def _gaze_loop(self) -> None:
        while self._running:
            try:
                feature = self.gaze.next_feature()
            except Exception as exc:
                self.metrics.log("gaze_error", error=str(exc))
                sleep(0.5)
                continue
            if feature is None:
                sleep(0.01)
                continue
            try:
                prediction = self.predictor.predict(feature)
            except Exception as exc:
                self.metrics.log("prediction_error", error=str(exc))
                sleep(0.05)
                continue
            target = self.windows.window_at_point(prediction.x, prediction.y)
            with self._lock:
                self._latest_prediction = prediction
                self._latest_window = target
                self._gaze_count += 1
                self._snapshot = replace(
                    self._snapshot,
                    gaze_x=prediction.x,
                    gaze_y=prediction.y,
                    confidence=prediction.confidence,
                    latency_ms=(perf_counter() - feature.timestamp) * 1000.0,
                    target_window=target,
                    model_source=prediction.source,
                    target_cell=prediction.cell_index,
                    preview_rgb=feature.preview_rgb,
                    face_bounds=feature.face_bounds,
                    face_center_offset=feature.face_center_offset,
                )

    def _overlay_tick(self) -> None:
        now = perf_counter()
        with self._lock:
            if now - self._last_fps_at >= 1.0:
                fps = (self._gaze_count - self._last_gaze_count) / (now - self._last_fps_at)
                self._last_gaze_count = self._gaze_count
                self._last_fps_at = now
                self._snapshot = replace(self._snapshot, fps=fps)

    def snapshot(self) -> OverlaySnapshot:
        with self._lock:
            return replace(self._snapshot)
