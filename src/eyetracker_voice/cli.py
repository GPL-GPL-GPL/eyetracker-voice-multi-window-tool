from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys

from .app import WorkflowApp
from .calibration import CalibrationModel
from .calibration_ui import CalibrationUi
from .config import AppConfig
from .data_collection_ui import DataCollectionUi
from .diagnostics import run_diagnostics
from .local_model import evaluate_local_model, train_local_model
from .metrics import MetricsLogger
from .predictors import LinearGazePredictor, LocalGridPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eyetracker-voice")
    parser.add_argument("--data-dir", help="Override the local app data directory.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--microphone-index", type=int)
    subparsers = parser.add_subparsers(dest="command", required=True)

    diagnostics = subparsers.add_parser("diagnostics", help="Check camera, mic, CUDA, display, packages, and windows.")
    diagnostics.add_argument("--skip-camera", action="store_true", help="Skip the camera probe.")

    subparsers.add_parser("calibrate", help="Run full-screen gaze calibration.")

    collect = subparsers.add_parser("collect-data", help="Collect local personalized gaze training samples.")
    collect.add_argument("--rows", type=int, default=3)
    collect.add_argument("--cols", type=int, default=3)
    collect.add_argument("--visits-per-cell", type=int, default=20)
    collect.add_argument("--dwell-seconds", type=float, default=0.6)
    collect.add_argument("--capture-seconds", type=float, default=1.0)
    collect.add_argument("--auto-capture", action="store_true", help="Capture after dwell timing instead of click/Space confirmation.")
    collect.add_argument("--no-quality-gate", action="store_true", help="Save all detected frames without quality rejection.")
    collect.add_argument("--setup-name", default="main_desk", help="Named setup/profile for this collection session.")
    collect.add_argument("--setup-notes", default="", help="Optional notes about camera, chair, lighting, or monitor layout.")

    train = subparsers.add_parser("train-model", help="Train a local personalized gaze classifier.")
    train.add_argument("--gate-accuracy", type=float, default=0.80)

    subparsers.add_parser("evaluate-model", help="Evaluate the saved local gaze classifier.")

    run = subparsers.add_parser("run", help="Run gaze-assisted push-to-talk dictation.")
    run.add_argument("--allow-failed-calibration", action="store_true", help="Run even if calibration score failed.")
    run.add_argument("--gaze-model", choices=["linear", "local"], default="linear")
    run.add_argument("--allow-unapproved-local-model", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    config = AppConfig(camera_index=args.camera_index, microphone_index=args.microphone_index)
    if args.data_dir:
        from pathlib import Path

        config.data_dir = Path(args.data_dir)
    config.ensure_dirs()
    return config


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    metrics = MetricsLogger(config.log_dir)

    if args.command == "diagnostics":
        result = run_diagnostics(config, include_camera=not args.skip_camera)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "calibrate":
        result = CalibrationUi(config, metrics).run()
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0 if result.status in {"moderate", "best_effort"} else 2

    if args.command == "collect-data":
        try:
            result = DataCollectionUi(
                config,
                metrics,
                rows=args.rows,
                cols=args.cols,
                visits_per_cell=args.visits_per_cell,
                dwell_seconds=args.dwell_seconds,
                capture_seconds=args.capture_seconds,
                manual_confirm=not args.auto_capture,
                quality_gate=not args.no_quality_gate,
                setup_name=args.setup_name,
                setup_notes=args.setup_notes,
            ).run()
        except RuntimeError as exc:
            print(f"Data collection stopped: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0

    if args.command == "train-model":
        try:
            result = train_local_model(config.dataset_dir, config.local_gaze_model_path, args.gate_accuracy)
        except Exception as exc:
            print(f"Could not train local gaze model: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["approved"] else 2

    if args.command == "evaluate-model":
        if not config.local_gaze_model_path.exists():
            print(f"No local model found at {config.local_gaze_model_path}. Run `eyetracker-voice train-model` first.", file=sys.stderr)
            return 2
        try:
            result = evaluate_local_model(config.dataset_dir, config.local_gaze_model_path)
        except Exception as exc:
            print(f"Could not evaluate local gaze model: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["approved"] else 2

    if args.command == "run":
        predictor = None
        if args.gaze_model == "local":
            try:
                predictor = LocalGridPredictor.load(config.local_gaze_model_path, args.allow_unapproved_local_model)
            except Exception as exc:
                print(f"Could not load approved local gaze model; falling back to linear model. Reason: {exc}", file=sys.stderr)
        if predictor is None:
            if not config.calibration_path.exists():
                print(f"No calibration found at {config.calibration_path}. Run `eyetracker-voice calibrate` first.", file=sys.stderr)
                return 2
            calibration = CalibrationModel.load(config.calibration_path)
            if calibration.score and calibration.score.status == "failed" and not args.allow_failed_calibration:
                print("Calibration score is failed. Re-run calibration or pass --allow-failed-calibration for R&D.", file=sys.stderr)
                return 2
            predictor = LinearGazePredictor(calibration)
        WorkflowApp(config, predictor, metrics).run()
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2
