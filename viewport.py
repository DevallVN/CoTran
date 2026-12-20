"""Canvas logic có letterbox, ánh xạ cửa sổ/DPI và buffer scale tái sử dụng."""

import pygame


LETTERBOX_COLOR = (6, 10, 16)


class Viewport:
    def __init__(self, logical_size, drawable_size, window_size=None):
        self.logical_size = tuple(logical_size)
        self.resize(drawable_size, window_size)

    def resize(self, drawable_size, window_size=None):
        for size in (self.logical_size, drawable_size, window_size or drawable_size):
            if len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
                raise ValueError("Viewport cần kích thước nguyên dương")
        self.drawable_size = tuple(drawable_size)
        self.window_size = tuple(window_size or drawable_size)
        lw, lh = self.logical_size
        dw, dh = self.drawable_size
        ratio = min(dw / lw, dh / lh)
        width = min(dw, max(1, round(lw * ratio)))
        height = min(dh, max(1, round(lh * ratio)))
        self.content_rect = pygame.Rect((dw - width) // 2, (dh - height) // 2, width, height)
        self._scaled = None

    def to_logical(self, point):
        """Input dùng đơn vị cửa sổ; framebuffer có thể có DPI khác."""
        x = point[0] * self.drawable_size[0] / self.window_size[0]
        y = point[1] * self.drawable_size[1] / self.window_size[1]
        rect = self.content_rect
        if not (rect.left <= x < rect.right and rect.top <= y < rect.bottom):
            return None
        return ((x - rect.left) * self.logical_size[0] / rect.width,
                (y - rect.top) * self.logical_size[1] / rect.height)

    def to_window(self, point):
        rect = self.content_rect
        x = rect.left + point[0] * rect.width / self.logical_size[0]
        y = rect.top + point[1] * rect.height / self.logical_size[1]
        return (x * self.window_size[0] / self.drawable_size[0],
                y * self.window_size[1] / self.drawable_size[1])

    def present(self, logical_surface, target):
        if logical_surface.get_size() != self.logical_size or target.get_size() != self.drawable_size:
            raise ValueError("Surface không khớp kích thước viewport")
        target.fill(LETTERBOX_COLOR)
        size = self.content_rect.size
        if size == self.logical_size:
            image = logical_surface
        else:
            if self._scaled is None:
                self._scaled = pygame.Surface(size, depth=logical_surface.get_bitsize())
            image = pygame.transform.smoothscale(logical_surface, size, self._scaled)
        target.blit(image, self.content_rect)
