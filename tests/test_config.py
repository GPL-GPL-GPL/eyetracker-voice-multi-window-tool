from eyetracker_voice.config import AppConfig


def test_config_paths_use_data_dir(tmp_path) -> None:
    config = AppConfig(data_dir=tmp_path)

    assert config.calibration_path == tmp_path / "calibration.json"
    assert config.log_dir == tmp_path / "logs"
    assert config.dataset_dir == tmp_path / "datasets"
    assert config.local_gaze_model_path == tmp_path / "models" / "local_gaze_model.joblib"


def test_config_ensure_dirs(tmp_path) -> None:
    config = AppConfig(data_dir=tmp_path)
    config.ensure_dirs()

    assert config.log_dir.exists()
