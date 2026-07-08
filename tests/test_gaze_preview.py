from types import SimpleNamespace

from eyetracker_voice.gaze import face_bounds_from_landmarks, face_center_offset
from eyetracker_voice.overlay import face_position_label


def landmark(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=0.0)


def test_face_bounds_from_landmarks_clamps_to_frame() -> None:
    bounds = face_bounds_from_landmarks(
        [landmark(-0.5, 0.25), landmark(0.75, 1.5), landmark(0.5, 0.5)],
        frame_width=640,
        frame_height=480,
    )

    assert bounds == (0, 120, 480, 480)


def test_face_center_offset_reports_centered_face() -> None:
    offset = face_center_offset((220, 140, 420, 340), 640, 480)

    assert abs(offset[0]) < 0.01
    assert abs(offset[1]) < 0.01
    assert face_position_label(offset) == "centered"


def test_face_position_label_reports_frame_direction() -> None:
    assert face_position_label((0.4, 0.0)) == "right of frame"
    assert face_position_label((-0.4, -0.4)) == "left of frame / high"
    assert face_position_label(None) == "not detected"
