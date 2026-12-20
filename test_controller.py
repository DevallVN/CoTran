"""Kiểm thử điều phối với worker giả: kiểm soát chính xác phản hồi đến muộn."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from ai_worker import AIResult
from controller import GameController, find_winning_cells
from settings import DISPLAY


class FakeWorker:
    def __init__(self):
        self.requests = []
        self.results = []
        self.closed = False
        self.cancel_count = 0

    def submit(self, request):
        self.requests.append(request)

    def poll(self):
        results, self.results = self.results, []
        return results

    def cancel_pending(self):
        self.cancel_count += 1

    def close(self):
        self.closed = True

    def reply(self, request, move=None, error=None):
        self.results.append(AIResult(request.generation, request.request_id, move, error, 12.5))


def state(game):
    return deepcopy(game.board), game.current_player, game.winner, game.is_draw


class GeometryTests(unittest.TestCase):
    def test_every_cell_center_maps_back_to_row_column(self):
        for row in range(15):
            for col in range(15):
                self.assertEqual(DISPLAY.cell_at(DISPLAY.cell_center(row, col)), (row, col))

    def test_edges_and_points_outside_board(self):
        x, y, side = DISPLAY.board_x, DISPLAY.board_y, DISPLAY.board_pixels
        self.assertEqual(DISPLAY.cell_at((x, y)), (0, 0))
        self.assertEqual(DISPLAY.cell_at((x + side - 1, y + side - 1)), (14, 14))
        for point in ((x - 1, y), (x, y - 1), (x + side, y), (x, y + side), (0, 0), (10000, 10000)):
            self.assertIsNone(DISPLAY.cell_at(point))
        self.assertEqual(DISPLAY.cell_at((x + DISPLAY.cell_size, y)), (0, 1))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.worker = FakeWorker()
        self.controller = GameController(self.worker)
        self.addCleanup(self.controller.close)

    def test_start_is_human_turn_and_has_presentation_event(self):
        c = self.controller
        self.assertEqual(c.game.current_player, 1)
        self.assertFalse(c.thinking)
        self.assertEqual(self.worker.requests, [])
        self.assertEqual([e.name for e in c.drain_events()], ["game_started"])
        self.assertEqual(c.drain_events(), [])

    def test_human_move_uses_core_and_sends_independent_snapshot(self):
        c = self.controller
        with patch.object(c.game, "place_piece", wraps=c.game.place_piece) as place:
            self.assertTrue(c.human_move(7, 7))
            place.assert_called_once_with(7, 7, 1)
        request = self.worker.requests[-1]
        self.assertIsNot(request.snapshot, c.game)
        self.assertIsNot(request.snapshot.board[0], c.game.board[0])
        request.snapshot.board[0][0] = 2
        self.assertEqual(c.game.board[0][0], 0)
        self.assertTrue(c.thinking)
        names = [e.name for e in c.drain_events()]
        self.assertEqual(names, ["game_started", "piece_placed", "turn_changed", "ai_thinking"])

    def test_click_spam_and_wrong_turn_do_not_queue_more_ai(self):
        c = self.controller
        self.assertTrue(c.human_move(7, 7))
        before = state(c.game)
        for _ in range(100):
            self.assertFalse(c.human_move(0, 0))
        self.assertEqual(len(self.worker.requests), 1)
        self.assertEqual(state(c.game), before)

    def test_outside_and_occupied_moves_are_rejected_on_human_turn(self):
        c = self.controller
        for move in ((-1, 0), (15, 0), (0, 15), (1.0, 1)):
            self.assertFalse(c.human_move(*move))
        self.assertTrue(c.human_move(7, 7))
        self.worker.reply(self.worker.requests[-1], (7, 8))
        c.update(0.016)
        before = state(c.game)
        self.assertFalse(c.human_move(7, 7))
        self.assertFalse(c.human_move(7, 8))
        self.assertEqual(state(c.game), before)

    def test_ai_response_uses_core_once_and_duplicate_is_ignored(self):
        c = self.controller
        c.human_move(7, 7)
        request = self.worker.requests[-1]
        self.worker.reply(request, (7, 8))
        self.worker.reply(request, (7, 8))
        with patch.object(c.game, "place_piece", wraps=c.game.place_piece) as place:
            c.update(0.016)
            place.assert_called_once_with(7, 8, 2)
        self.assertEqual(c.last_move, (7, 8))
        self.assertEqual(c.game.current_player, 1)
        self.assertFalse(c.thinking)
        self.assertEqual(c.last_ai_ms, 12.5)

    def test_difficulty_changes_only_on_new_game_for_all_levels(self):
        c = self.controller
        for level in ("easy", "hard", "normal"):
            previous = c.active_level
            c.select_level(level)
            self.assertEqual(c.active_level, previous)
            c.new_game()
            self.assertEqual(c.active_level, level)
            c.human_move(7, 7)
            self.assertEqual(self.worker.requests[-1].level, level)

    def test_reset_discards_late_ai_even_when_new_game_is_waiting_for_ai(self):
        c = self.controller
        c.human_move(7, 7)
        old = self.worker.requests[-1]
        generation = c.generation
        c.select_level("hard")
        c.new_game()
        self.assertGreater(c.generation, generation)
        self.assertEqual(c.game.board, [[0] * 15 for _ in range(15)])
        self.assertFalse(c.thinking)
        c.human_move(0, 0)
        new = self.worker.requests[-1]
        self.worker.reply(old, (1, 1))
        c.update(0.016)
        self.assertEqual(c.game.board[1][1], 0)
        self.assertIs(c.pending, new)
        self.worker.reply(new, (0, 1))
        c.update(0.016)
        self.assertEqual(c.game.board[0][1], 2)
        self.assertEqual(c.game.board[1][1], 0)
        self.assertEqual(c.active_level, "hard")

    def test_unknown_request_id_in_same_generation_is_ignored(self):
        c = self.controller
        c.human_move(7, 7)
        request = self.worker.requests[-1]
        self.worker.results.append(AIResult(c.generation, request.request_id + 1, (0, 0)))
        c.update(0.016)
        self.assertEqual(c.game.board[0][0], 0)
        self.assertIs(c.pending, request)

    def test_none_error_and_invalid_ai_response_require_explicit_retry(self):
        for move, error in ((None, None), ((7, 7), None), ((15, 0), None), ((1, 2, 3), None), ((1, 1), "test")):
            with self.subTest(move=move, error=error):
                c = self.controller
                c.new_game()
                c.human_move(7, 7)
                before = state(c.game)
                request = self.worker.requests[-1]
                self.worker.reply(request, move, error)
                with self.assertLogs("controller", level="WARNING"):
                    c.update(0.016)
                self.assertEqual(state(c.game), before)
                self.assertIsNotNone(c.ai_error)
                self.assertFalse(c.thinking)
                count = len(self.worker.requests)
                c.update(0.016)
                self.assertEqual(len(self.worker.requests), count)
                self.assertFalse(c.human_move(0, 0))
                self.assertTrue(c.retry_ai())
                retry = self.worker.requests[-1]
                self.assertNotEqual(retry.request_id, request.request_id)
                self.worker.reply(request, (0, 0))
                self.worker.reply(retry, (7, 8))
                c.update(0.016)
                self.assertIsNone(c.ai_error)
                self.assertEqual(c.game.board[0][0], 0)
                self.assertEqual(c.game.board[7][8], 2)

    def test_worker_submit_failure_does_not_leave_thinking_state_stuck(self):
        c = self.controller
        with patch.object(self.worker, "submit", side_effect=RuntimeError("test")):
            with self.assertLogs("controller", level="WARNING"):
                self.assertTrue(c.human_move(7, 7))
        self.assertFalse(c.thinking)
        self.assertIsNotNone(c.ai_error)
        self.assertTrue(c.retry_ai())

    def test_human_win_four_directions_blocks_more_moves_and_highlights_chain(self):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            with self.subTest(direction=(dr, dc)):
                c = self.controller
                c.new_game()
                c.drain_events()
                line = [(5 + i * dr, 5 + i * dc) for i in range(5)]
                for row, col in line[:-1]:
                    c.game.board[row][col] = 1
                count = len(self.worker.requests)
                self.assertTrue(c.human_move(*line[-1]))
                self.assertEqual(c.game.winner, 1)
                self.assertEqual(set(c.winning_cells), set(line))
                self.assertFalse(c.human_move(0, 0))
                self.assertEqual(len(self.worker.requests), count)
                self.assertIn("game_won", [e.name for e in c.drain_events()])

    def test_ai_win_updates_outcome_and_winning_cells(self):
        c = self.controller
        for col in range(4):
            c.game.board[7][col] = 2
        c.human_move(0, 0)
        self.worker.reply(self.worker.requests[-1], (7, 4))
        c.update(0.016)
        self.assertEqual(c.game.winner, 2)
        self.assertEqual(c.winning_cells, tuple((7, col) for col in range(5)))
        self.assertFalse(c.human_move(0, 1))

    def test_draw_does_not_schedule_ai(self):
        c = self.controller
        c.game.board = [[1 if (r + col // 2) % 2 == 0 else 2 for col in range(15)] for r in range(15)]
        c.game.board[14][13] = 0
        self.assertTrue(c.human_move(14, 13))
        self.assertTrue(c.game.is_draw)
        self.assertIsNone(c.game.winner)
        self.assertEqual(c.winning_cells, ())
        self.assertEqual(self.worker.requests, [])
        self.assertIn("game_drawn", [e.name for e in c.drain_events()])

    def test_highlight_includes_overline_and_multiple_winning_directions(self):
        c = self.controller
        for offset in (-2, -1, 1, 2, 3):
            c.game.board[7][7 + offset] = 1
            c.game.board[7 + offset][7] = 1
        self.assertEqual(find_winning_cells(c.game, (7, 7)), ())
        c.human_move(7, 7)
        expected = {(7, 7 + i) for i in range(-2, 4)} | {(7 + i, 7) for i in range(-2, 4)}
        self.assertEqual(set(c.winning_cells), expected)

    def test_close_while_thinking_is_idempotent_and_ignores_results(self):
        c = self.controller
        c.human_move(7, 7)
        request = self.worker.requests[-1]
        before = state(c.game)
        c.close()
        c.close()
        self.worker.reply(request, (7, 8))
        c.update(1)
        self.assertTrue(self.worker.closed)
        self.assertEqual(state(c.game), before)
        self.assertFalse(c.human_move(0, 0))
        self.assertFalse(c.new_game())


if __name__ == "__main__":
    unittest.main(verbosity=2)
