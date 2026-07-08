from eyetracker_voice.grid import GridSpec
from eyetracker_voice.windows import Rect


def test_grid_cell_mapping_and_centers() -> None:
    grid = GridSpec.from_rect(3, 3, Rect(0, 0, 900, 600))

    assert grid.cell_count == 9
    assert grid.cell_center(0) == (150, 100)
    assert grid.cell_center(8) == (750, 500)
    assert grid.cell_for_point(899, 599) == 8
    assert grid.cell_for_point(1, 1) == 0
