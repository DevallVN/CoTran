"""Kiểm thử worker process thật trên Windows/spawn, không cần Pygame."""

from copy import deepcopy
from time import perf_counter, sleep
import unittest

from ai_worker import AIRequest, AIWorker
from controller import GameController
from game import CaroGame


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker = AIWorker()
        self.addCleanup(self.worker.close)

    def wait_for_results(self, count=1):
        results = []
        deadline = perf_counter() + 8
        while len(results) < count and perf_counter() < deadline:
            results.extend(self.worker.poll())
            sleep(0.005)
        self.assertEqual(len(results), count, "Worker không phản hồi trong thời gian kiểm thử")
        return results

    def test_all_three_ai_levels_choose_legal_moves_in_real_process(self):
        for index, level in enumerate(("easy", "normal", "hard"), 1):
            with self.subTest(level=level):
                game = CaroGame()
                game.place_piece(7, 7, 1)
                before = deepcopy(game.board)
                self.worker.submit(AIRequest(index, index, level, game))
                result = self.wait_for_results()[0]
                self.assertIsNone(result.error)
                self.assertEqual((result.generation, result.request_id), (index, index))
                self.assertTrue(game.is_valid_move(*result.move, 2))
                self.assertEqual(game.board, before)
                if level == "hard":
                    self.assertIsNotNone(result.stats)
                    self.assertGreaterEqual(result.stats["completed_depth"], 1)

    def test_only_latest_waiting_request_is_run(self):
        game = CaroGame()
        game.place_piece(7, 7, 1)
        for index, level in ((1, "hard"), (2, "easy"), (3, "normal")):
            self.worker.submit(AIRequest(index, index, level, deepcopy(game)))
        results = self.wait_for_results(2)
        self.assertEqual([result.request_id for result in results], [1, 3])

    def test_cancel_drops_queued_request(self):
        game = CaroGame()
        game.place_piece(7, 7, 1)
        self.worker.submit(AIRequest(1, 1, "hard", game))
        self.worker.submit(AIRequest(2, 2, "easy", game))
        self.worker.cancel_pending()
        self.assertEqual(self.wait_for_results()[0].request_id, 1)
        self.assertEqual(self.worker.poll(), [])
        self.assertIsNone(self.worker._queued)

    def test_worker_reports_ai_exception_and_can_accept_next_job(self):
        game = CaroGame()
        game.place_piece(7, 7, 1)
        self.worker.submit(AIRequest(1, 1, "unknown", game))
        self.assertIsNotNone(self.wait_for_results()[0].error)
        self.worker.submit(AIRequest(2, 2, "normal", game))
        self.assertIsNone(self.wait_for_results()[0].error)

    def test_crashed_process_reports_error_and_can_restart_on_retry(self):
        game = CaroGame()
        game.place_piece(7, 7, 1)
        self.worker.submit(AIRequest(1, 1, "hard", game))
        self.worker._process.terminate()
        self.worker._process.join(timeout=1)
        self.assertIsNotNone(self.wait_for_results()[0].error)
        self.worker.submit(AIRequest(2, 2, "normal", game))
        self.assertIsNone(self.wait_for_results()[0].error)

    def test_controller_reset_ignores_real_late_hard_reply(self):
        controller = GameController(self.worker, level="hard")
        self.addCleanup(controller.close)
        controller.human_move(7, 7)
        old_id = controller.pending.request_id
        controller.select_level("easy")
        controller.new_game()
        controller.human_move(0, 0)
        new_id = controller.pending.request_id
        observed = []
        original_poll = self.worker.poll

        def poll():
            results = original_poll()
            observed.extend(result.request_id for result in results)
            return results

        self.worker.poll = poll
        deadline = perf_counter() + 8
        checked_old = False
        while controller.thinking and perf_counter() < deadline:
            controller.update(0.005)
            if old_id in observed and new_id not in observed:
                self.assertEqual(sum(cell != 0 for row in controller.game.board for cell in row), 1)
                self.assertEqual(controller.game.board[0][0], 1)
                checked_old = True
            sleep(0.005)
        self.assertTrue(checked_old)
        self.assertEqual(observed, [old_id, new_id])
        self.assertFalse(controller.thinking)
        self.assertIsNone(controller.ai_error)
        self.assertEqual(sum(cell != 0 for row in controller.game.board for cell in row), 2)

    def test_close_while_hard_is_running_terminates_child_and_is_idempotent(self):
        game = CaroGame()
        game.place_piece(7, 7, 1)
        self.worker.submit(AIRequest(1, 1, "hard", game))
        self.worker.close()
        self.worker.close()
        self.assertFalse(self.worker.alive)
        self.assertEqual(self.worker.poll(), [])
        with self.assertRaises(RuntimeError):
            self.worker.submit(AIRequest(2, 2, "easy", game))


if __name__ == "__main__":
    unittest.main(verbosity=2)
