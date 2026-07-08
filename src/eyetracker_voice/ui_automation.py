from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from .windows import Rect


@dataclass(slots=True)
class EditableControl:
    rect: Rect
    name: str = ""
    control_type: str = ""
    automation_id: str = ""


@dataclass(slots=True)
class SprayResult:
    x: int
    y: int
    snapped: bool
    distance_px: float | None
    control: EditableControl | None = None


def distance_to_rect(x: float, y: float, rect: Rect) -> float:
    dx = max(rect.left - x, 0, x - rect.right)
    dy = max(rect.top - y, 0, y - rect.bottom)
    return float(hypot(dx, dy))


def resolve_spray_target(
    gaze_x: float,
    gaze_y: float,
    controls: list[EditableControl],
    snap_radius_px: int = 96,
) -> SprayResult:
    ranked = sorted(
        ((distance_to_rect(gaze_x, gaze_y, control.rect), control) for control in controls),
        key=lambda item: item[0],
    )
    if ranked and ranked[0][0] <= snap_radius_px:
        distance, control = ranked[0]
        click_x, click_y = control.rect.clamp_point(gaze_x, gaze_y)
        return SprayResult(click_x, click_y, True, distance, control)
    return SprayResult(int(gaze_x), int(gaze_y), False, None, None)


class UiAutomationController:
    EDITABLE_CONTROL_TYPES = {"Edit", "Document"}

    def __init__(self) -> None:
        from pywinauto import Desktop

        self._desktop = Desktop(backend="uia")

    def editable_controls_for_window(self, handle: int) -> list[EditableControl]:
        try:
            window = self._desktop.window(handle=handle)
            descendants = window.descendants()
        except Exception:
            return []

        controls: list[EditableControl] = []
        for control in descendants:
            try:
                control_type = control.friendly_class_name()
                if control_type not in self.EDITABLE_CONTROL_TYPES:
                    continue
                rect = control.rectangle()
                if rect.width() <= 4 or rect.height() <= 4:
                    continue
                controls.append(
                    EditableControl(
                        rect=Rect(rect.left, rect.top, rect.right, rect.bottom),
                        name=control.window_text(),
                        control_type=control_type,
                        automation_id=getattr(control.element_info, "automation_id", "") or "",
                    )
                )
            except Exception:
                continue
        return controls
