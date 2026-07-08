from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import ctypes


@dataclass(slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def clamp_point(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(max(self.left, min(self.right - 1, x))),
            int(max(self.top, min(self.bottom - 1, y))),
        )


@dataclass(slots=True)
class WindowInfo:
    handle: int
    title: str
    class_name: str
    process_id: int
    rect: Rect


@dataclass(slots=True)
class WindowFilter:
    ignored_process_ids: set[int] = field(default_factory=set)
    ignored_handles: set[int] = field(default_factory=set)
    ignored_class_names: set[str] = field(default_factory=lambda: {"Progman", "WorkerW", "Shell_TrayWnd", "DV2ControlHost"})
    ignored_titles: set[str] = field(default_factory=lambda: {"EyeTracker Voice Overlay"})

    def allows(self, window: WindowInfo) -> bool:
        if window.process_id in self.ignored_process_ids:
            return False
        if window.handle in self.ignored_handles:
            return False
        if window.class_name in self.ignored_class_names:
            return False
        if window.title in self.ignored_titles:
            return False
        return True


def set_dpi_awareness() -> None:
    if not hasattr(ctypes, "windll"):
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def virtual_screen_bounds() -> Rect:
    if not hasattr(ctypes, "windll"):
        return Rect(0, 0, 1920, 1080)
    user32 = ctypes.windll.user32
    return Rect(
        user32.GetSystemMetrics(76),
        user32.GetSystemMetrics(77),
        user32.GetSystemMetrics(76) + user32.GetSystemMetrics(78),
        user32.GetSystemMetrics(77) + user32.GetSystemMetrics(79),
    )


def filtered_windows(windows: Iterable[WindowInfo], window_filter: WindowFilter | None = None) -> list[WindowInfo]:
    if window_filter is None:
        return list(windows)
    return [window for window in windows if window_filter.allows(window)]


def window_at_point(
    x: float,
    y: float,
    windows: Iterable[WindowInfo],
    window_filter: WindowFilter | None = None,
) -> WindowInfo | None:
    for window in filtered_windows(windows, window_filter):
        if window.rect.contains(x, y):
            return window
    return None


class WindowsController:
    def __init__(self, window_filter: WindowFilter | None = None) -> None:
        set_dpi_awareness()
        import win32api
        import win32con
        import win32gui
        import win32process

        self.win32api = win32api
        self.win32con = win32con
        self.win32gui = win32gui
        self.win32process = win32process
        self.window_filter = window_filter

    def enumerate_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []

        def callback(handle: int, _extra: object) -> bool:
            if not self.win32gui.IsWindowVisible(handle):
                return True
            title = self.win32gui.GetWindowText(handle).strip()
            if not title:
                return True
            left, top, right, bottom = self.win32gui.GetWindowRect(handle)
            rect = Rect(left, top, right, bottom)
            if rect.width <= 20 or rect.height <= 20:
                return True
            _, process_id = self.win32process.GetWindowThreadProcessId(handle)
            class_name = self.win32gui.GetClassName(handle)
            window = WindowInfo(handle, title, class_name, process_id, rect)
            if self.window_filter is None or self.window_filter.allows(window):
                windows.append(window)
            return True

        self.win32gui.EnumWindows(callback, None)
        return windows

    def window_at_point(self, x: float, y: float) -> WindowInfo | None:
        return window_at_point(x, y, self.enumerate_windows())

    def focus_window(self, handle: int) -> None:
        self.win32gui.ShowWindow(handle, self.win32con.SW_RESTORE)
        try:
            self.win32gui.SetForegroundWindow(handle)
        except Exception:
            self.win32gui.BringWindowToTop(handle)
            self.win32gui.SetActiveWindow(handle)

    def click(self, x: int, y: int) -> None:
        self.win32api.SetCursorPos((x, y))
        self.win32api.mouse_event(self.win32con.MOUSEEVENTF_LEFTDOWN, x, y, 0, 0)
        self.win32api.mouse_event(self.win32con.MOUSEEVENTF_LEFTUP, x, y, 0, 0)
