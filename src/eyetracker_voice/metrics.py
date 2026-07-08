from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json


SENSITIVE_KEY_PARTS = (
    "audio",
    "error",
    "frame",
    "image",
    "screenshot",
    "title",
    "transcript",
    "text",
    "video",
)


def _safe_value(value: Any) -> Any:
    if is_dataclass(value):
        return _safe_value(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _safe_value(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(inner) for inner in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def redact_metrics(fields: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        lowered = key.lower()
        if any(part in lowered for part in SENSITIVE_KEY_PARTS):
            if lowered.endswith("_chars") or lowered.endswith("_count") or lowered.endswith("_ms"):
                safe[key] = _safe_value(value)
            else:
                safe[f"{key}_redacted"] = True
            continue
        safe[key] = _safe_value(value)
    return safe


class MetricsLogger:
    def __init__(self, log_dir: Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = self.log_dir / f"metrics-{stamp}.jsonl"

    def log(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **redact_metrics(fields),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
