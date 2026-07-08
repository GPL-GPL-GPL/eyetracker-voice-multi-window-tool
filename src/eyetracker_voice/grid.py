from __future__ import annotations

from dataclasses import asdict, dataclass

from .windows import Rect


@dataclass(slots=True)
class GridSpec:
    rows: int
    cols: int
    screen_left: int
    screen_top: int
    screen_width: int
    screen_height: int

    @property
    def cell_count(self) -> int:
        return self.rows * self.cols

    @classmethod
    def from_rect(cls, rows: int, cols: int, rect: Rect) -> "GridSpec":
        return cls(rows, cols, rect.left, rect.top, rect.width, rect.height)

    @classmethod
    def from_dict(cls, payload: dict) -> "GridSpec":
        return cls(
            rows=int(payload["rows"]),
            cols=int(payload["cols"]),
            screen_left=int(payload["screen_left"]),
            screen_top=int(payload["screen_top"]),
            screen_width=int(payload["screen_width"]),
            screen_height=int(payload["screen_height"]),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def cell_index(self, row: int, col: int) -> int:
        return row * self.cols + col

    def row_col(self, cell_index: int) -> tuple[int, int]:
        return cell_index // self.cols, cell_index % self.cols

    def cell_rect(self, cell_index: int) -> Rect:
        row, col = self.row_col(cell_index)
        cell_width = self.screen_width / self.cols
        cell_height = self.screen_height / self.rows
        left = int(self.screen_left + col * cell_width)
        top = int(self.screen_top + row * cell_height)
        right = int(self.screen_left + (col + 1) * cell_width)
        bottom = int(self.screen_top + (row + 1) * cell_height)
        return Rect(left, top, right, bottom)

    def cell_center(self, cell_index: int) -> tuple[float, float]:
        rect = self.cell_rect(cell_index)
        return rect.left + rect.width / 2.0, rect.top + rect.height / 2.0

    def cell_for_point(self, x: float, y: float) -> int:
        col = min(self.cols - 1, max(0, int((x - self.screen_left) / max(self.screen_width / self.cols, 1))))
        row = min(self.rows - 1, max(0, int((y - self.screen_top) / max(self.screen_height / self.rows, 1))))
        return self.cell_index(row, col)
