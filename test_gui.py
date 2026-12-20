"""Kiểm thử tự động bằng SDL dummy; không thay thế kiểm thử cửa sổ bằng mắt."""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import unittest
from unittest.mock import patch

try:
    import pygame
except ImportError:
    pygame = None

if pygame is not None:
    from app import GameApplication
    from renderer import HOVER_COLOR, LAST_COLOR, WIN_COLOR
    from ui import VIETNAMESE_SAMPLE

from controller import GameController
from settings import DISPLAY
from test_controller import FakeWorker, state


@unittest.skipIf(pygame is None, "Cần .venv với requirements.txt để kiểm thử renderer Pygame")
class PygameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_driver = os.environ.get("SDL_VIDEODRIVER")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.display.init()
        pygame.display.set_mode((DISPLAY.width, DISPLAY.height))

    @classmethod
    def tearDownClass(cls):
        pygame.quit()
        if cls.old_driver is None:
            os.environ.pop("SDL_VIDEODRIVER", None)
        else:
            os.environ["SDL_VIDEODRIVER"] = cls.old_driver

    def setUp(self):
        self.worker = FakeWorker()
        self.controller = GameController(self.worker)
        self.surface = pygame.Surface((DISPLAY.width, DISPLAY.height))
        self.app = GameApplication(self.surface, self.controller)
        self.addCleanup(self.app.close)

    def click(self, point, button=1):
        self.app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=point, button=button)])

    def button_point(self, action):
        button = next(b for b in self.app.renderer.ui.buttons if b.action == action)
        return pygame.Rect(button.bounds).center

    def sample_cell_background(self, row, col):
        return tuple(self.surface.get_at((DISPLAY.board_x + col * 40 + 5, DISPLAY.board_y + row * 40 + 5)))[:3]

    def test_font_covers_vietnamese_characters(self):
        font = self.app.renderer.text.fonts[18, False]
        characters = VIETNAMESE_SAMPLE + "ĂăÂâĐđÊêÔôƠơƯư" + "".join(chr(i) for i in range(0x1EA0, 0x1EFA))
        self.assertTrue(all(metric is not None for metric in font.metrics(characters)))

    def test_left_click_places_piece_and_other_buttons_do_not(self):
        point = DISPLAY.cell_center(7, 7)
        self.click(point, 3)
        self.assertEqual(self.worker.requests, [])
        self.click(point, 1)
        self.assertEqual(self.controller.game.board[7][7], 1)
        self.assertEqual(len(self.worker.requests), 1)

    def test_click_outside_and_click_spam_while_ai_is_thinking(self):
        self.click((DISPLAY.board_x - 1, DISPLAY.board_y))
        self.click((DISPLAY.board_x + DISPLAY.board_pixels, DISPLAY.board_y))
        self.assertEqual(self.worker.requests, [])
        self.click(DISPLAY.cell_center(7, 7))
        before = state(self.controller.game)
        self.app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=DISPLAY.cell_center(0, 0), button=1) for _ in range(50)])
        self.assertEqual(state(self.controller.game), before)
        self.assertEqual(len(self.worker.requests), 1)

    def test_level_buttons_defer_until_new_game(self):
        for level in ("easy", "hard", "normal"):
            active = self.controller.active_level
            self.click(self.button_point(level))
            self.assertEqual(self.controller.active_level, active)
            self.assertEqual(self.controller.next_level, level)
            self.click(self.button_point("new_game"))
            self.assertEqual(self.controller.active_level, level)

    def test_ui_reset_during_ai_work_rejects_late_reply(self):
        self.click(DISPLAY.cell_center(7, 7))
        old = self.worker.requests[-1]
        self.click(self.button_point("new_game"))
        self.worker.reply(old, (7, 8))
        self.app.update(0.016)
        self.assertEqual(self.controller.game.board, [[0] * 15 for _ in range(15)])
        self.app.render()

    def test_hover_last_move_and_win_highlights_are_rendered(self):
        self.app.mouse = DISPLAY.cell_center(0, 0)
        self.app.render()
        self.assertEqual(self.sample_cell_background(0, 0), HOVER_COLOR)
        self.click(DISPLAY.cell_center(7, 7))
        self.app.render()
        self.assertEqual(self.sample_cell_background(7, 7), LAST_COLOR)
        self.controller.new_game()
        for col in range(4):
            self.controller.game.board[7][col] = 1
        self.click(DISPLAY.cell_center(7, 4))
        self.app.update(0.016)
        self.app.render()
        for col in range(5):
            self.assertEqual(self.sample_cell_background(7, col), WIN_COLOR)
        self.assertIn("game_won", [e.name for e in self.app.renderer.last_events])

    def test_renderer_reads_state_without_placing_or_changing_game(self):
        self.click(DISPLAY.cell_center(7, 7))
        before = state(self.controller.game)
        with patch.object(self.controller.game, "place_piece", side_effect=AssertionError("renderer không được đặt quân")):
            for _ in range(3):
                self.app.update(0.016)
                self.app.render()
        self.assertEqual(state(self.controller.game), before)

    def test_all_outcomes_and_error_screen_render_without_exception(self):
        for winner, draw in ((1, False), (2, False), (None, True), (None, False)):
            self.controller.game.winner, self.controller.game.is_draw = winner, draw
            self.app.render()
        self.controller.ai_error = "Máy chưa thể đi. Hãy thử lại hoặc chơi lại."
        self.app.render()
        self.assertEqual(self.app.renderer.ui.action_at(self.button_point("retry"), self.controller), "retry")

    def test_retry_button_sends_a_new_request_after_failure(self):
        self.click(DISPLAY.cell_center(7, 7))
        old = self.worker.requests[-1]
        self.worker.reply(old, error="test")
        with self.assertLogs("controller", level="WARNING"):
            self.app.update(0.016)
        self.click(self.button_point("retry"))
        self.assertTrue(self.controller.thinking)
        self.assertEqual(len(self.worker.requests), 2)
        self.assertNotEqual(self.worker.requests[-1].request_id, old.request_id)

    def test_close_button_window_close_and_escape_are_safe_while_thinking(self):
        for method in ("button", "window", "escape"):
            with self.subTest(method=method):
                worker = FakeWorker()
                controller = GameController(worker)
                app = GameApplication(self.surface, controller)
                controller.human_move(7, 7)
                if method == "button":
                    app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=self.button_point("quit"), button=1)])
                elif method == "window":
                    app.handle_events([pygame.event.Event(pygame.QUIT)])
                else:
                    app.handle_events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)])
                self.assertFalse(app.running)
                self.assertTrue(worker.closed)
                app.update(1)
                app.render()


if __name__ == "__main__":
    unittest.main(verbosity=2)
