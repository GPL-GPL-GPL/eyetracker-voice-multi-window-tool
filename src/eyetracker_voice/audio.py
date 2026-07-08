from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, sleep
import threading

import numpy as np


@dataclass(slots=True)
class Recording:
    samples: np.ndarray
    sample_rate: int
    duration_ms: float


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    duration_ms: float
    audio_duration_ms: float


class AudioRecorder:
    def __init__(self, sample_rate: int = 16000, device: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._started_at = 0.0

    def start(self) -> None:
        import sounddevice as sd

        with self._lock:
            self._chunks = []
            self._started_at = perf_counter()

        def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if status:
                pass
            with self._lock:
                self._chunks.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> Recording:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._lock:
            chunks = self._chunks
            self._chunks = []
            started_at = self._started_at
        samples = np.concatenate(chunks, axis=0).reshape(-1) if chunks else np.zeros(0, dtype=np.float32)
        return Recording(samples=samples, sample_rate=self.sample_rate, duration_ms=(perf_counter() - started_at) * 1000.0)


class LocalTranscriber:
    def __init__(self, model_name: str, device: str, compute_type: str) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self) -> object:
        if self._model is None:
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
            except Exception:
                if self.device == "cuda":
                    self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
                else:
                    raise
        return self._model

    def transcribe(self, recording: Recording) -> TranscriptionResult:
        started = perf_counter()
        model = self._load()
        segments, _info = model.transcribe(
            recording.samples,
            language="en",
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return TranscriptionResult(
            text=text,
            duration_ms=(perf_counter() - started) * 1000.0,
            audio_duration_ms=recording.duration_ms,
        )


def paste_text(text: str, restore_delay_ms: int = 500) -> None:
    import keyboard
    import pyperclip

    previous = pyperclip.paste()
    pyperclip.copy(text)
    keyboard.press_and_release("ctrl+v")
    if restore_delay_ms >= 0:
        sleep(restore_delay_ms / 1000.0)
        pyperclip.copy(previous)
