import json

from eyetracker_voice.metrics import MetricsLogger, redact_metrics


def test_redact_metrics_removes_text_payloads() -> None:
    redacted = redact_metrics(
        {
            "transcript": "hello secret",
            "raw_audio": b"not json anyway",
            "inserted_chars": 12,
            "error": "window title or private path",
            "window_title": "Claude",
            "window_title_chars": 6,
        }
    )

    assert "transcript" not in redacted
    assert redacted["transcript_redacted"] is True
    assert "raw_audio" not in redacted
    assert redacted["raw_audio_redacted"] is True
    assert redacted["inserted_chars"] == 12
    assert redacted["error_redacted"] is True
    assert redacted["window_title_redacted"] is True
    assert redacted["window_title_chars"] == 6


def test_metrics_logger_writes_jsonl_without_transcript(tmp_path) -> None:
    logger = MetricsLogger(tmp_path)
    logger.log("transcription_inserted", transcript="secret words", inserted_chars=12)

    payload = json.loads(logger.path.read_text(encoding="utf-8").strip())

    assert payload["event"] == "transcription_inserted"
    assert payload["transcript_redacted"] is True
    assert payload["inserted_chars"] == 12
    assert "secret words" not in logger.path.read_text(encoding="utf-8")
