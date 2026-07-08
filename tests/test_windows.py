from eyetracker_voice.windows import Rect, WindowFilter, WindowInfo, filtered_windows, window_at_point


def test_rect_contains_and_clamps() -> None:
    rect = Rect(10, 20, 30, 40)

    assert rect.contains(10, 20)
    assert not rect.contains(30, 40)
    assert rect.clamp_point(100, -10) == (29, 20)


def test_window_at_point_uses_input_order_as_z_order() -> None:
    bottom = WindowInfo(1, "bottom", "class", 1, Rect(0, 0, 300, 300))
    top = WindowInfo(2, "top", "class", 2, Rect(50, 50, 100, 100))

    assert window_at_point(75, 75, [top, bottom]) == top
    assert window_at_point(10, 10, [top, bottom]) == bottom
    assert window_at_point(400, 400, [top, bottom]) is None


def test_window_filter_skips_overlay_self_and_shell_windows() -> None:
    windows = [
        WindowInfo(1, "EyeTracker Voice Overlay", "TkTopLevel", 10, Rect(0, 0, 100, 100)),
        WindowInfo(2, "Program Manager", "Progman", 20, Rect(0, 0, 100, 100)),
        WindowInfo(3, "VS Code", "Chrome_WidgetWin_1", 30, Rect(0, 0, 100, 100)),
        WindowInfo(4, "Same process helper", "Chrome_WidgetWin_1", 40, Rect(0, 0, 100, 100)),
    ]
    window_filter = WindowFilter(ignored_process_ids={40})

    assert filtered_windows(windows, window_filter) == [windows[2]]
    assert window_at_point(10, 10, windows, window_filter) == windows[2]
