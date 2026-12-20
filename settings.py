"""Cấu hình hiển thị và hình học bàn cờ, không phụ thuộc Pygame."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DisplaySettings:
    width: int = 1100
    height: int = 790
    target_fps: int = 60
    board_x: int = 38
    board_y: int = 132
    cell_size: int = 40
    board_size: int = 15
    panel_x: int = 674
    panel_width: int = 388

    @property
    def board_pixels(self):
        return self.cell_size * self.board_size

    def cell_at(self, position):
        x, y = position
        if not (self.board_x <= x < self.board_x + self.board_pixels
                and self.board_y <= y < self.board_y + self.board_pixels):
            return None
        return (int((y - self.board_y) // self.cell_size),
                int((x - self.board_x) // self.cell_size))

    def cell_center(self, row, col):
        return (self.board_x + col * self.cell_size + self.cell_size // 2,
                self.board_y + row * self.cell_size + self.cell_size // 2)


LEVEL_NAMES = {"easy": "Dễ", "normal": "Thường", "hard": "Khó"}
ALGORITHM_NAMES = {"easy": "Random AI", "normal": "Heuristic AI", "hard": "Minimax AI"}
DEFAULT_LEVEL = "normal"
DISPLAY = DisplaySettings()
