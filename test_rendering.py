"""RENDER-01: lớp vẽ, cache, alpha, điểm neo, viewport và bảo toàn gameplay."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import os
from pathlib import Path
import tempfile
from time import perf_counter, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
try:
    import pygame
except ImportError:
    pygame = None

if pygame is not None:
    from app import GameApplication
    from asset_manager import AssetManager
    from presentation import RenderState, SpriteItem, sort_by_feet
    from renderer import BoardRenderer, RENDER_LAYERS
    from viewport import LETTERBOX_COLOR, Viewport

from controller import GameController
from settings import DISPLAY
from test_controller import FakeWorker, state


@unittest.skipIf(pygame is None, "Cần .venv/Pygame để kiểm thử RENDER-01")
class PygameCase(unittest.TestCase):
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


class AssetTests(PygameCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.root = Path(self.temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(Path(__file__).resolve().parent))
        self.addCleanup(self.temp.cleanup)
        image = pygame.Surface((16, 16), pygame.SRCALPHA)
        image.set_at((5, 5), (200, 100, 50, 128))
        pygame.image.save(image, self.root / "alpha.png")
        self.assets = AssetManager(self.root)

    def test_image_is_loaded_once_and_surface_is_reused(self):
        with patch("pygame.image.load", wraps=pygame.image.load) as load:
            image = self.assets.get_image("alpha.png")
            for _ in range(10):
                self.assertIs(self.assets.get_image("alpha.png"), image)
            load.assert_called_once()
        self.assertEqual(self.assets.disk_reads, 1)

    def test_png_alpha_and_sprite_frame_are_preserved(self):
        image = self.assets.get_image("alpha.png")
        self.assertEqual(image.get_at((0, 0)).a, 0)
        self.assertEqual(image.get_at((5, 5)).a, 128)
        frame = self.assets.get_frame("alpha.png", (4, 4, 4, 4))
        self.assertEqual(frame.get_at((1, 1)).a, 128)
        self.assertIs(frame, self.assets.get_frame("alpha.png", (4, 4, 4, 4)))
        target = pygame.Surface((16, 16))
        target.fill((20, 30, 40))
        target.blit(image, (0, 0))
        self.assertEqual(tuple(target.get_at((0, 0)))[:3], (20, 30, 40))

    def test_scaled_image_and_frame_are_cached_without_mutating_original(self):
        image = self.assets.get_image("alpha.png")
        before = pygame.image.tobytes(image, "RGBA")
        with patch("pygame.transform.smoothscale", wraps=pygame.transform.smoothscale) as scale:
            resized = self.assets.get_image("alpha.png", size=(32, 32))
            self.assertIs(resized, self.assets.get_image("alpha.png", size=(32, 32)))
            frame = self.assets.get_frame("alpha.png", (0, 0, 8, 8), size=(24, 24))
            self.assertIs(frame, self.assets.get_frame("alpha.png", (0, 0, 8, 8), size=(24, 24)))
            self.assertEqual(scale.call_count, 2)
        self.assertEqual(pygame.image.tobytes(image, "RGBA"), before)
        self.assertEqual(resized.get_at((0, 0)).a, 0)

    def test_missing_asset_is_logged_once_and_negative_cached(self):
        with self.assertLogs("asset_manager", level="WARNING") as messages:
            for _ in range(10):
                self.assertIsNone(self.assets.get_image("missing.png"))
        self.assertEqual(len(messages.output), 1)
        self.assertEqual(self.assets.disk_reads, 1)
        fallback = pygame.Surface((8, 8), pygame.SRCALPHA)
        with self.assertNoLogs("asset_manager", level="WARNING"):
            image = self.assets.get_image("missing.png", fallback=fallback, size=(12, 12))
            self.assertIs(image, self.assets.get_image("missing.png", fallback=fallback, size=(12, 12)))

    def test_invalid_image_and_out_of_bounds_frame_use_safe_fallback(self):
        (self.root / "bad.png").write_bytes(b"not a png")
        with self.assertLogs("asset_manager", level="WARNING"):
            self.assertIsNone(self.assets.get_image("bad.png"))
            self.assertIsNone(self.assets.get_frame("alpha.png", (15, 0, 4, 4)))
        with self.assertNoLogs("asset_manager", level="WARNING"):
            self.assertIsNone(self.assets.get_image("bad.png"))
            self.assertIsNone(self.assets.get_frame("alpha.png", (15, 0, 4, 4)))
        with self.assertLogs("asset_manager", level="WARNING"):
            self.assertIsNone(self.assets.get_frame("alpha.png", (0, 0, 0, 4)))

    def test_path_outside_assets_is_rejected_without_reading_it(self):
        with self.assertLogs("asset_manager", level="WARNING"):
            self.assertIsNone(self.assets.get_image("../outside.png"))
        self.assertEqual(self.assets.disk_reads, 0)

    def test_scaled_lru_is_bounded(self):
        assets = AssetManager(self.root, scaled_cache_limit=2)
        first = assets.get_image("alpha.png", size=(20, 20))
        assets.get_image("alpha.png", size=(24, 24))
        assets.get_image("alpha.png", size=(28, 28))
        self.assertEqual(assets.cache_info["scaled"], 2)
        self.assertIsNot(first, assets.get_image("alpha.png", size=(20, 20)))
        self.assertEqual(assets.disk_reads, 1)


class ViewportTests(PygameCase):
    def test_all_cells_map_correctly_across_sizes_and_simulated_dpi(self):
        for size in ((1100, 790), (880, 632), (1920, 1080), (640, 480), (600, 780), (960, 540)):
            for dpi in (1.0, 1.25, 1.5, 1.75, 2.0):
                with self.subTest(size=size, dpi=dpi):
                    drawable = tuple(round(value * dpi) for value in size)
                    viewport = Viewport((1100, 790), drawable, size)
                    for row in range(15):
                        for col in range(15):
                            point = viewport.to_window(DISPLAY.cell_center(row, col))
                            logical = viewport.to_logical(tuple(round(v) for v in point))
                            self.assertEqual(DISPLAY.cell_at(logical), (row, col))

    def test_content_is_centered_and_aspect_ratio_has_only_pixel_rounding(self):
        for size in ((1280, 720), (600, 780), (640, 480), (1920, 1080)):
            viewport = Viewport((1100, 790), size)
            rect = viewport.content_rect
            self.assertLessEqual(abs(rect.left - (size[0] - rect.right)), 1)
            self.assertLessEqual(abs(rect.top - (size[1] - rect.bottom)), 1)
            self.assertLessEqual(abs(rect.width / 1100 - rect.height / 790), 1 / 790)
            self.assertTrue(pygame.Rect((0, 0), size).contains(rect))

    def test_letterbox_and_right_bottom_edges_are_not_clickable(self):
        viewport = Viewport((1100, 790), (1400, 790))
        rect = viewport.content_rect
        for point in ((0, 0), (rect.left - 1, 100), (rect.right, 100), (rect.left, rect.bottom)):
            self.assertIsNone(viewport.to_logical(point))
        self.assertEqual(viewport.to_logical(rect.topleft), (0, 0))

    def test_scale_buffer_is_reused_and_letterbox_is_filled(self):
        viewport = Viewport((1100, 790), (1400, 900))
        source = pygame.Surface((1100, 790))
        source.fill((100, 130, 160))
        target = pygame.Surface((1400, 900))
        viewport.present(source, target)
        buffer = viewport._scaled
        viewport.present(source, target)
        self.assertIs(viewport._scaled, buffer)
        self.assertEqual(tuple(target.get_at((0, 0)))[:3], LETTERBOX_COLOR)
        self.assertEqual(tuple(target.get_at(viewport.content_rect.center))[:3], (100, 130, 160))


class LayerAndSpriteTests(PygameCase):
    def setUp(self):
        self.controller = GameController(FakeWorker())
        self.addCleanup(self.controller.close)
        self.surface = pygame.Surface((1100, 790))

    def test_render_passes_have_exact_order_and_ui_is_last(self):
        renderer = BoardRenderer(mode="sprites")
        observed = []
        patches = []
        for index, layer in enumerate(RENDER_LAYERS):
            def paint(surface, view, mouse, hover, fps, layer=layer, index=index):
                self.assertIsInstance(view, RenderState)
                observed.append(layer)
                surface.set_at((0, 0), (index, 0, 0))
            patches.append(patch.object(renderer, "_draw_" + layer, side_effect=paint))
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        renderer.draw(self.surface, self.controller)
        self.assertEqual(observed, list(RENDER_LAYERS))
        self.assertEqual(self.surface.get_at((0, 0)).r, 5)

    def test_render_state_is_independent_and_immutable(self):
        c = self.controller
        c.human_move(7, 7)
        view = RenderState.capture(c)
        c.new_game()
        self.assertEqual(view.game.board[7][7], 1)
        with self.assertRaises(TypeError):
            view.game.board[0][0] = 2
        with self.assertRaises(FrozenInstanceError):
            view.game.current_player = 1

    def test_225_sprites_render_without_mutation_or_reloading_assets(self):
        renderer = BoardRenderer(mode="sprites")
        original = state(self.controller.game)
        view = RenderState.capture(self.controller)
        board = tuple(tuple(1 if (r + c // 2) % 2 == 0 else 2 for c in range(15)) for r in range(15))
        view = replace(view, game=replace(view.game, board=board, is_draw=True))
        reads = renderer.assets.disk_reads
        with patch("pygame.image.load", side_effect=AssertionError("Không được đọc ảnh mỗi frame")):
            for _ in range(5):
                renderer.draw(self.surface, view)
        self.assertEqual(renderer.last_unit_count, 225)
        self.assertEqual(renderer.last_sprite_count, 225)
        self.assertEqual(renderer.assets.disk_reads, reads)
        self.assertEqual(state(self.controller.game), original)

    def test_sprite_anchor_and_transparent_corner(self):
        image = pygame.Surface((10, 20), pygame.SRCALPHA)
        image.set_at((5, 19), (255, 0, 0, 255))
        sprite = SpriteItem(image, (50, 70))
        self.assertEqual(sprite.top_left, (45, 50))
        self.surface.fill((20, 30, 40))
        self.surface.blit(sprite.image, sprite.top_left)
        self.assertEqual(tuple(self.surface.get_at((45, 50)))[:3], (20, 30, 40))
        self.assertEqual(tuple(self.surface.get_at((50, 69)))[:3], (255, 0, 0))
        self.assertEqual(SpriteItem(image, (50, 70), anchor=(0, 0)).top_left, (50, 70))

    def test_foot_sorting_is_stable_and_controls_overlap(self):
        back = pygame.Surface((30, 30))
        front = pygame.Surface((30, 30))
        back.fill((255, 0, 0))
        front.fill((0, 0, 255))
        a, b = SpriteItem(back, (100, 100), stable_id=1), SpriteItem(front, (105, 110), stable_id=2)
        self.assertEqual(sort_by_feet([b, a]), [a, b])
        for item in sort_by_feet([b, a]):
            self.surface.blit(item.image, item.top_left)
        self.assertEqual(tuple(self.surface.get_at((100, 90)))[:3], (0, 0, 255))
        self.assertEqual([i.stable_id for i in sort_by_feet([replace(a, stable_id=3), a])], [1, 3])

    def test_missing_assets_fall_back_to_xo_and_do_not_raise(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.assertTrue(Path(temp.name).resolve().is_relative_to(Path(__file__).resolve().parent))
        self.addCleanup(temp.cleanup)
        assets = AssetManager(temp.name)
        with self.assertLogs("asset_manager", level="WARNING") as errors:
            renderer = BoardRenderer(mode="sprites", assets=assets)
        self.assertEqual(len(errors.output), 4)
        self.controller.game.board[7][7] = 1
        self.controller.game.board[7][8] = 2
        with self.assertNoLogs("asset_manager", level="WARNING"):
            with patch.object(renderer, "draw_piece", wraps=renderer.draw_piece) as draw:
                renderer.draw(self.surface, self.controller)
                self.assertEqual(draw.call_count, 2)
        self.assertEqual(renderer.last_sprite_count, 0)
        self.assertEqual(renderer.last_unit_count, 2)

    def test_modes_and_resize_do_not_mutate_game_or_issue_ai_requests(self):
        app = GameApplication(self.surface, self.controller, render_mode="sprites")
        self.addCleanup(app.close)
        original = state(self.controller.game)
        reads = app.renderer.assets.disk_reads
        for size in ((880, 632), (1280, 720), (600, 780), (1100, 790)):
            app.handle_events([pygame.event.Event(pygame.VIDEORESIZE, size=size, w=size[0], h=size[1]),
                               pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F2)])
            app.render()
        self.assertEqual(state(self.controller.game), original)
        self.assertEqual(self.controller.worker.requests, [])
        self.assertEqual(app.renderer.assets.disk_reads, reads)

    def test_resized_ui_and_cells_are_clickable_but_letterbox_is_not(self):
        app = GameApplication(self.surface, self.controller, render_mode="sprites")
        self.addCleanup(app.close)
        app.resize((1400, 790))
        app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(20, 200))])
        self.assertEqual(self.controller.worker.requests, [])
        point = app.viewport.to_window(DISPLAY.cell_center(14, 14))
        app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)])
        self.assertEqual(self.controller.game.board[14][14], 1)
        button = next(b for b in app.renderer.ui.buttons if b.action == "new_game")
        point = app.viewport.to_window(pygame.Rect(button.bounds).center)
        app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point)])
        self.assertEqual(self.controller.game.board, [[0] * 15 for _ in range(15)])


class RealWorkerResizeTests(PygameCase):
    def test_resize_reset_and_exit_with_real_hard_worker(self):
        controller = GameController(level="hard")
        self.addCleanup(controller.close)
        app = GameApplication(pygame.Surface((1100, 790)), controller, render_mode="sprites")
        self.addCleanup(app.close)
        self.assertTrue(controller.human_move(7, 7))
        before = state(controller.game)
        for size in ((640, 480), (1280, 720), (600, 780)):
            app.handle_events([pygame.event.Event(pygame.VIDEORESIZE, size=size, w=size[0], h=size[1])])
            app.render()
        self.assertTrue(controller.thinking)
        self.assertEqual(state(controller.game), before)
        controller.new_game()
        deadline = perf_counter() + 8
        while controller.worker._inflight is not None and perf_counter() < deadline:
            app.update(0.005)
            sleep(0.005)
        self.assertIsNone(controller.worker._inflight)
        self.assertEqual(controller.game.board, [[0] * 15 for _ in range(15)])
        controller.human_move(0, 0)
        app.handle_events([pygame.event.Event(pygame.QUIT)])
        self.assertFalse(controller.worker.alive)
        self.assertFalse(app.running)


if __name__ == "__main__":
    unittest.main(verbosity=2)
