from eyetracker_voice.ui_automation import EditableControl, distance_to_rect, resolve_spray_target
from eyetracker_voice.windows import Rect


def test_distance_to_rect_zero_inside() -> None:
    assert distance_to_rect(15, 15, Rect(10, 10, 20, 20)) == 0


def test_spray_snaps_to_nearby_editable() -> None:
    control = EditableControl(Rect(100, 100, 220, 140), name="input", control_type="Edit")
    result = resolve_spray_target(110, 92, [control], snap_radius_px=96)

    assert result.snapped is True
    assert result.control == control
    assert result.x == 110
    assert result.y == 100


def test_spray_falls_back_to_gaze_point() -> None:
    control = EditableControl(Rect(500, 500, 600, 540), name="input", control_type="Edit")
    result = resolve_spray_target(110, 92, [control], snap_radius_px=96)

    assert result.snapped is False
    assert result.control is None
    assert result.x == 110
    assert result.y == 92
