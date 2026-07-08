import json
from pathlib import Path

from eyetracker_voice.gaze import FeatureEstimate
from eyetracker_voice.grid import GridSpec
from eyetracker_voice.local_model import evaluate_local_model, feature_vector_from_record, split_records, train_local_model
from eyetracker_voice.predictors import LinearGazePredictor, LocalGridPredictor
from eyetracker_voice.calibration import fit_calibration, GazeSample


def write_synthetic_session(
    root: Path,
    session_id: str,
    grid: GridSpec,
    samples_per_cell: int = 4,
    setup_name: str = "main_desk",
) -> None:
    session = root / session_id
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "session_id": session_id,
                "setup_name": setup_name,
                "setup_notes": "",
                "screen_geometry": {"left": 0, "top": 0, "right": 900, "bottom": 600, "width": 900, "height": 600},
                "grid": grid.to_dict(),
                "camera_index": 0,
                "camera_frame_size": [640, 480],
                "created_at": "now",
                "crop_sizes": {"face": [256, 256], "eye": [128, 80]},
                "privacy": {"stores_full_frames": False},
                "sample_goal_per_cell": samples_per_cell,
            }
        ),
        encoding="utf-8",
    )
    with (session / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for cell in range(grid.cell_count):
            row, col = grid.row_col(cell)
            for index in range(samples_per_cell):
                features = [0.0] * 10
                features[0] = row
                features[1] = col
                features[2] = cell
                features[3] = index * 0.001
                record = {
                    "sample_id": f"{cell}-{index}",
                    "session_id": session_id,
                    "setup_name": setup_name,
                    "visit_id": f"{session_id}-{cell}-{index // 2}",
                    "target_cell": cell,
                    "frame_width": 640,
                    "frame_height": 480,
                    "features": features,
                    "face_center_offset": [0.0, 0.0],
                    "face_bounds": [180, 80, 460, 380],
                    "left_eye_bounds": [220, 140, 300, 180],
                    "right_eye_bounds": [340, 140, 420, 180],
                    "crops": {"face": "crops/fake.jpg"},
                    "quality": {"brightness": 0.5, "blur": 10.0},
                }
                handle.write(json.dumps(record) + "\n")


def test_split_records_prefers_session_holdout(tmp_path) -> None:
    grid = GridSpec(3, 3, 0, 0, 900, 600)
    for session_id in ["a", "b", "c"]:
        write_synthetic_session(tmp_path, session_id, grid, samples_per_cell=1)

    from eyetracker_voice.dataset import load_records

    split = split_records(load_records(tmp_path))

    assert split.strategy == "session_held_out"
    assert {record["session_id"] for record in split.validation} == {"b"}
    assert {record["session_id"] for record in split.test} == {"c"}


def test_train_evaluate_and_load_local_model(tmp_path) -> None:
    grid = GridSpec(3, 3, 0, 0, 900, 600)
    write_synthetic_session(tmp_path, "a", grid, samples_per_cell=5)
    write_synthetic_session(tmp_path, "b", grid, samples_per_cell=5)
    write_synthetic_session(tmp_path, "c", grid, samples_per_cell=5, setup_name="evening_light")
    model_path = tmp_path / "model.joblib"

    report = train_local_model(tmp_path, model_path, gate_accuracy=0.80)
    evaluation = evaluate_local_model(tmp_path, model_path)
    predictor = LocalGridPredictor.load(model_path)

    feature = FeatureEstimate(
        features=[1.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        confidence=1.0,
        frame_width=640,
        frame_height=480,
        timestamp=1.0,
        face_bounds=(180, 80, 460, 380),
        left_eye_bounds=(220, 140, 300, 180),
        right_eye_bounds=(340, 140, 420, 180),
        face_center_offset=(0.0, 0.0),
    )
    prediction = predictor.predict(feature)

    assert report["approved"] is True
    assert report["dataset_evaluation"]["by_setup"]["main_desk"]["sample_count"] == 90
    assert report["dataset_evaluation"]["by_setup"]["evening_light"]["sample_count"] == 45
    assert report["test_by_session"]["c"]["sample_count"] == 45
    assert evaluation["approved"] is True
    assert evaluation["current_dataset"]["by_setup"]["main_desk"]["sample_count"] == 90
    assert evaluation["current_dataset"]["by_session"]["c"]["sample_count"] == 45
    assert prediction.cell_index == 5
    assert prediction.confidence > 0.3


def test_feature_vector_shape_from_record(tmp_path) -> None:
    grid = GridSpec(3, 3, 0, 0, 900, 600)
    write_synthetic_session(tmp_path, "a", grid, samples_per_cell=1)
    from eyetracker_voice.dataset import load_records

    vector = feature_vector_from_record(load_records(tmp_path)[0])

    assert len(vector) == 24


def test_linear_predictor_preserves_calibration_behavior() -> None:
    samples = [GazeSample([float(index)], index * 10, index * 20) for index in range(6)]
    model = fit_calibration(samples, 900, 600)
    predictor = LinearGazePredictor(model)
    feature = FeatureEstimate([3.0], 1.0, 640, 480, 1.0)

    prediction = predictor.predict(feature)

    assert abs(prediction.x - 30) < 1
    assert abs(prediction.y - 60) < 1
    assert prediction.source == "linear"
