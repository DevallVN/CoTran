"""Game loop: input → controller update → render. AI nằm ở process riêng."""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from controller import GameController
from renderer import BoardRenderer
from settings import DISPLAY, LEVEL_NAMES
from viewport import Viewport


class GameApplication:
    def __init__(self, surface, controller=None, settings=DISPLAY, *, render_mode="xo"):
        self.surface = surface
        self.settings = settings
        self.logical_surface = pygame.Surface((settings.width, settings.height))
        self.viewport = Viewport(self.logical_surface.get_size(), surface.get_size(), self._window_size())
        self.renderer = BoardRenderer(settings, mode=render_mode)
        self.controller = controller if controller is not None else GameController()
        self.running = True
        self.mouse = (-1, -1)
        self.fps = 0.0

    def _window_size(self):
        if pygame.display.get_surface() is self.surface:
            return pygame.display.get_window_size()
        return self.surface.get_size()

    def resize(self, size):
        size = tuple(map(int, size))
        if min(size) < 1:
            return
        if size == self.viewport.window_size and self.surface.get_size() == self.viewport.drawable_size:
            return
        if pygame.display.get_surface() is self.surface:
            self.surface = pygame.display.set_mode(size, pygame.RESIZABLE)
        else:
            self.surface = pygame.Surface(size)
        self.viewport.resize(self.surface.get_size(), self._window_size())

    def handle_events(self, events):
        for event in events:
            if not self.running:
                break
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                self.close()
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F2:
                self.renderer.toggle_mode()
            elif event.type == pygame.VIDEORESIZE:
                self.resize(event.size)
            elif event.type == pygame.WINDOWSIZECHANGED:
                self.resize((event.x, event.y))
            elif event.type == pygame.MOUSEMOTION:
                self.mouse = self.viewport.to_logical(event.pos) or (-1, -1)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = self.viewport.to_logical(event.pos)
                self.mouse = point or (-1, -1)
                if point is None:
                    continue
                if self.renderer.mode_button.collidepoint(point):
                    self.renderer.toggle_mode()
                    continue
                action = self.renderer.ui.action_at(point, self.controller)
                if action == "quit":
                    self.close()
                elif action == "new_game":
                    self.controller.new_game()
                elif action == "retry":
                    self.controller.retry_ai()
                elif action in LEVEL_NAMES:
                    self.controller.select_level(action)
                else:
                    cell = self.settings.cell_at(point)
                    if cell is not None:
                        self.controller.human_move(*cell)

    def update(self, delta_time):
        if self.running:
            self.controller.update(delta_time)
            self.renderer.present_events(self.controller.drain_events())

    def render(self):
        if not self.running:
            return
        hover = self.settings.cell_at(self.mouse)
        if hover is not None and not self.controller.can_human_move(*hover):
            hover = None
        self.renderer.draw(self.logical_surface, self.controller, mouse=self.mouse, hover=hover, fps=self.fps)
        self.viewport.present(self.logical_surface, self.surface)

    def close(self):
        if self.running:
            self.running = False
            self.controller.close()


def run(render_mode="xo"):
    pygame.display.init()
    app = None
    try:
        surface = pygame.display.set_mode((DISPLAY.width, DISPLAY.height), pygame.RESIZABLE)
        pygame.display.set_caption("CoTran — Rendering Prototype V0.2")
        app = GameApplication(surface, render_mode=render_mode)
        clock = pygame.time.Clock()
        while app.running:
            delta_time = clock.tick(DISPLAY.target_fps) / 1000.0
            app.fps = clock.get_fps()
            app.handle_events(pygame.event.get())
            app.update(delta_time)
            app.render()
            if app.running:
                pygame.display.flip()
    finally:
        if app is not None:
            app.close()
        pygame.quit()
