from pathlib import Path

from eyetracker_voice.calibration import (
    CalibrationModel,
    GazeSample,
    calibration_status,
    fit_calibration,
    score_calibration,
    split_train_validation,
)


def test_fit_and_predict_linear_mapping() -> None:
    samples = []
    for x in range(5):
        for y in range(4):
            features = [float(x), float(y), float(x + y)]
            samples.append(GazeSample(features, target_x=100 + x * 40, target_y=50 + y * 30))

    model = fit_calibration(samples, 1920, 1080)
    predicted_x, predicted_y = model.predict([2.0, 3.0, 5.0])

    assert abs(predicted_x - 180) < 1
    assert abs(predicted_y - 140) < 1


def test_score_calibration_statuses() -> None:
    samples = [
        GazeSample([0.0], 0, 0),
        GazeSample([1.0], 100, 0),
        GazeSample([2.0], 200, 0),
        GazeSample([3.0], 300, 0),
        GazeSample([4.0], 400, 0),
        GazeSample([5.0], 500, 0),
    ]
    model = fit_calibration(samples, 800, 600)
    score = score_calibration(model, samples, region_radius_px=20)

    assert score.status == "moderate"
    assert score.region_hit_rate == 1.0


def test_calibration_status_thresholds() -> None:
    assert calibration_status(199, 0.70) == "moderate"
    assert calibration_status(250, 0.60) == "best_effort"
    assert calibration_status(330, 0.80) == "failed"
    assert calibration_status(150, 0.40) == "failed"


def test_split_train_validation_keeps_holdout() -> None:
    samples = [GazeSample([float(index)], index, index) for index in range(12)]
    train, validation = split_train_validation(samples)

    assert len(train) == 10
    assert len(validation) == 2
    assert validation[0].target_x == 4
    assert validation[1].target_x == 9


def test_calibration_model_round_trip(tmp_path: Path) -> None:
    model = CalibrationModel(
        coefficients=[[1.0, 2.0], [3.0, 4.0]],
        feature_count=1,
        screen_left=-100,
        screen_top=10,
        screen_width=1920,
        screen_height=1080,
        created_at="now",
    )
    path = tmp_path / "calibration.json"
    model.save(path)

    loaded = CalibrationModel.load(path)

    assert loaded.predict([2.0]) == (7.0, 10.0)
    assert loaded.screen_left == -100
    assert loaded.screen_top == 10
