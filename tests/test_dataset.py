import json

import numpy as np

from eyetracker_voice.dataset import (
    DatasetSessionWriter,
    crop_rgb,
    estimate_storage_bytes,
    load_records,
    load_summary,
    quality_rejection_reason,
)
from eyetracker_voice.gaze import FeatureEstimate
from eyetracker_voice.grid import GridSpec


def synthetic_feature() -> FeatureEstimate:
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    image[120:180, 220:300] = [220, 220, 220]
    return FeatureEstimate(
        features=[0.1 * index for index in range(10)],
        confidence=1.0,
        frame_width=640,
        frame_height=480,
        timestamp=1.0,
        preview_rgb=image,
        face_bounds=(180, 80, 460, 380),
        left_eye_bounds=(220, 140, 300, 180),
        right_eye_bounds=(340, 140, 420, 180),
        face_center_offset=(0.0, 0.0),
    )


def test_crop_rgb_resizes_without_full_frame_storage() -> None:
    feature = synthetic_feature()
    crop = crop_rgb(feature.preview_rgb, feature.left_eye_bounds, (128, 80))

    assert crop is not None
    assert crop.size == (128, 80)


def test_dataset_writer_saves_manifest_crops_and_records(tmp_path) -> None:
    grid = GridSpec(3, 3, 0, 0, 900, 600)
    writer = DatasetSessionWriter(
        tmp_path,
        grid,
        camera_index=0,
        sample_goal_per_cell=20,
        setup_name="main_desk",
        setup_notes="normal coding posture",
    )

    record = writer.save_sample(synthetic_feature(), 4, 450, 300, "visit-1")
    summary = writer.write_summary(rejected_count=2, rejection_reasons={"too_blurry": 2})
    manifest = json.loads((summary.session_path / "manifest.json").read_text(encoding="utf-8"))
    saved_summary = load_summary(summary.session_path)
    records = load_records(tmp_path)

    assert record is not None
    assert summary.sample_count == 1
    assert summary.counts_by_cell["4"] == 1
    assert summary.rejected_count == 2
    assert summary.rejection_reasons["too_blurry"] == 2
    assert summary.storage_bytes > 0
    assert summary.balanced_enough is False
    assert summary.status == "completed"
    assert saved_summary is not None
    assert saved_summary["setup_name"] == "main_desk"
    assert saved_summary["rejected_count"] == 2
    assert manifest["setup_name"] == "main_desk"
    assert manifest["setup_notes"] == "normal coding posture"
    assert manifest["screen_geometry"]["width"] == 900
    assert manifest["camera_frame_size"] == [640, 480]
    assert manifest["privacy"]["stores_full_frames"] is False
    assert "face" in record["crops"]
    assert (summary.session_path / record["crops"]["face"]).exists()
    assert records[0]["target_cell"] == 4
    assert records[0]["setup_name"] == "main_desk"
    assert records[0]["setup_notes"] == "normal coding posture"
    assert "preview_rgb" not in records[0]


def test_storage_estimate_scales_with_sample_count() -> None:
    assert estimate_storage_bytes(10) == estimate_storage_bytes(1) * 10


def test_quality_gate_accepts_reasonable_synthetic_feature() -> None:
    assert quality_rejection_reason(synthetic_feature(), min_blur=0.0) is None


def test_quality_gate_rejects_off_center_face() -> None:
    feature = synthetic_feature()
    feature.face_center_offset = (0.9, 0.0)

    assert quality_rejection_reason(feature) == "face_not_centered"
