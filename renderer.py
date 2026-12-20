"""Vẽ bàn cờ và quân cờ; không đặt quân hoặc quyết định thắng/thua."""

import pygame

from asset_manager import AssetManager
from presentation import RenderState, SpriteItem, sort_by_feet
from settings import DISPLAY
from ui import BG, BLUE, MUTED, RED, TEXT, GameUI, TextPainter


BOARD_COLOR = (239, 232, 213)
WIN_COLOR = (186, 222, 194)
LAST_COLOR = (249, 224, 164)
HOVER_COLOR = (224, 235, 211)
RENDER_LAYERS = ("terrain", "environment", "board_overlay", "units", "foreground", "user_interface")


class BoardRenderer:
    def __init__(self, settings=DISPLAY, *, mode="xo", assets=None):
        if mode not in ("xo", "sprites"):
            raise ValueError("Chế độ vẽ phải là xo hoặc sprites")
        self.settings = settings
        self.mode = mode
        self.assets = assets if assets is not None else AssetManager()
        self.text = TextPainter()
        self.ui = GameUI(settings, self.text)
        self.last_events = ()
        side = settings.board_pixels
        self.background = pygame.Surface((side, side))
        self.background.fill(BOARD_COLOR)
        self.grid = pygame.Surface((side, side), pygame.SRCALPHA)
        for i in range(settings.board_size + 1):
            p = i * settings.cell_size
            pygame.draw.line(self.grid, (203, 191, 166), (p, 0), (p, side))
            pygame.draw.line(self.grid, (203, 191, 166), (0, p), (side, p))
        pygame.draw.rect(self.grid, (177, 161, 132), self.grid.get_rect(), 1)
        # Nạp sẵn cả hai mode. Chuyển mode/resize không đọc lại ảnh từ ổ đĩa.
        self.unit_frames = {
            player: self.assets.get_frame("characters/placeholder_units.png", ((player - 1) * 64, 0, 64, 80), size=(34, 46))
            for player in (1, 2)
        }
        tile = self.assets.get_image("terrain/placeholder_tile.png", size=(settings.cell_size, settings.cell_size))
        self.sprite_background = self.background.copy()
        if tile is not None:
            for row in range(settings.board_size):
                for col in range(settings.board_size):
                    self.sprite_background.blit(tile, (col * settings.cell_size, row * settings.cell_size))
        grass = self.assets.get_image("environment/placeholder_grass.png", size=(12, 16))
        self.environment = () if grass is None else (
            SpriteItem(grass, (settings.board_x + 13, settings.board_y + side - 4), stable_id=0),
            SpriteItem(grass, (settings.board_x + side - 10, settings.board_y + 22), stable_id=1),
        )
        self.selection = self.assets.get_image("effects/placeholder_selection.png", size=(37, 37))
        self.mode_button = pygame.Rect(settings.panel_x, 74, settings.panel_width, 30)
        self.last_layers = ()
        self.last_unit_count = 0
        self.last_sprite_count = 0

    def toggle_mode(self):
        self.mode = "xo" if self.mode == "sprites" else "sprites"

    def present_events(self, events):
        # Điểm nối presentation tương lai; hiện tại highlight đọc từ view-state.
        self.last_events = tuple(events)

    def _cell_rect(self, row, col):
        s = self.settings
        return pygame.Rect(s.board_x + col * s.cell_size + 2,
                           s.board_y + row * s.cell_size + 2, s.cell_size - 3, s.cell_size - 3)

    def draw_piece(self, surface, player, center, *, ghost=False):
        """Thay phương thức này bằng vẽ sprite sau này, không cần sửa core/AI."""
        x, y = center
        radius = self.settings.cell_size // 3 - 1
        color = (184, 145, 126) if ghost else RED if player == 1 else BLUE
        width = 2 if ghost else 3
        if player == 1:
            pygame.draw.line(surface, color, (x - radius, y - radius), (x + radius, y + radius), width)
            pygame.draw.line(surface, color, (x - radius, y + radius), (x + radius, y - radius), width)
        else:
            pygame.draw.circle(surface, color, center, radius + 1, width)

    def draw(self, surface, controller, *, mouse=(-1, -1), hover=None, fps=0):
        view = RenderState.capture(controller)
        for layer in RENDER_LAYERS:
            getattr(self, "_draw_" + layer)(surface, view, mouse, hover, fps)
        self.last_layers = RENDER_LAYERS

    def _draw_terrain(self, surface, view, mouse, hover, fps):
        s = self.settings
        surface.fill(BG)
        pygame.draw.rect(surface, (71, 66, 55), (s.board_x - 4, s.board_y - 4, s.board_pixels + 8, s.board_pixels + 8), border_radius=4)
        surface.blit(self.sprite_background if self.mode == "sprites" else self.background, (s.board_x, s.board_y))

    def _draw_environment(self, surface, view, mouse, hover, fps):
        if self.mode == "sprites":
            for item in sort_by_feet(self.environment):
                surface.blit(item.image, item.top_left)

    def _draw_board_overlay(self, surface, view, mouse, hover, fps):
        s = self.settings
        surface.blit(self.grid, (s.board_x, s.board_y))
        if hover is not None:
            pygame.draw.rect(surface, HOVER_COLOR, self._cell_rect(*hover))
            self.draw_piece(surface, 1, s.cell_center(*hover), ghost=True)
        if view.last_move is not None:
            pygame.draw.rect(surface, LAST_COLOR, self._cell_rect(*view.last_move))
        for cell in view.winning_cells:
            pygame.draw.rect(surface, WIN_COLOR, self._cell_rect(*cell))

    def _draw_units(self, surface, view, mouse, hover, fps):
        items = []
        self.last_unit_count = 0
        for row, cells in enumerate(view.game.board):
            for col, player in enumerate(cells):
                if player:
                    self.last_unit_count += 1
                    center = self.settings.cell_center(row, col)
                    image = self.unit_frames[player] if self.mode == "sprites" else None
                    if image is None:
                        self.draw_piece(surface, player, center)
                    else:
                        items.append(SpriteItem(image, (center[0], center[1] + 14), stable_id=row * 15 + col))
        for item in sort_by_feet(items):
            surface.blit(item.image, item.top_left)
        self.last_sprite_count = len(items)

    def _draw_foreground(self, surface, view, mouse, hover, fps):
        if view.last_move is not None:
            pygame.draw.rect(surface, (185, 145, 57), self._cell_rect(*view.last_move), width=2)
            if self.mode == "sprites" and self.selection is not None:
                item = SpriteItem(self.selection, self.settings.cell_center(*view.last_move), anchor=(0.5, 0.5))
                surface.blit(item.image, item.top_left)

    def _draw_user_interface(self, surface, view, mouse, hover, fps):
        s = self.settings
        self.text.draw(surface, "CoTran", (38, 25), 36, TEXT, True)
        self.text.draw(surface, "CARO · NGƯỜI ĐẤU VỚI MÁY", (40, 80), 16, MUTED)
        for i in range(s.board_size):
            x, y = s.cell_center(i, i)
            self.text.draw(surface, str(i + 1), (x, s.board_y - 17), 14, MUTED, anchor="center")
            self.text.draw(surface, str(i + 1), (21, y), 14, MUTED, anchor="center")
        self.ui.draw(surface, view, mouse, fps)
        pygame.draw.rect(surface, (24, 34, 47), self.mode_button, border_radius=8)
        label = "Hiển thị: Placeholder · F2: X/O" if self.mode == "sprites" else "Hiển thị: X/O · F2: Placeholder"
        if self.mode == "sprites" and any(image is None for image in self.unit_frames.values()):
            label = "Hiển thị: X/O dự phòng · F2"
        self.text.draw(surface, label, self.mode_button.center, 14, MUTED, anchor="center")
        self.text.draw(surface, "5 quân liên tiếp trở lên là thắng · Không xét chặn hai đầu", (38, 756), 16, MUTED)
        self.text.draw(surface, "RENDERING 0.2", (s.width - 38, 766), 14, MUTED, anchor="midright")
