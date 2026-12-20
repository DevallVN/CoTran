"""Kiem tra phep doi nhan va cach ghi ket qua doi chung."""

import unittest
from unittest.mock import Mock, patch

from ai import SearchConfig
from benchmark_ai import AI03_OPENINGS, run_benchmark, state, view_for_player
from game import CaroGame


class BenchmarkTests(unittest.TestCase):
    def test_first_player_view_swaps_labels_and_preserves_legal_moves(self):
        game = CaroGame()
        self.assertTrue(game.place_piece(7, 7, 1))
        self.assertTrue(game.place_piece(7, 8, 2))
        before = state(game)
        view = view_for_player(game, 1)
        self.assertEqual(view.current_player, 2)
        self.assertEqual(view.board[7][7], 2)
        self.assertEqual(view.board[7][8], 1)
        self.assertEqual(view.get_legal_moves(2), game.get_legal_moves(1))
        self.assertTrue(view.place_piece(7, 9, 2))
        self.assertEqual(state(game), before)

    def test_second_player_view_keeps_labels_and_is_independent(self):
        game = CaroGame()
        self.assertTrue(game.place_piece(7, 7, 1))
        before = state(game)
        view = view_for_player(game, 2)
        self.assertEqual(state(view), before)
        self.assertTrue(view.place_piece(7, 8, 2))
        self.assertEqual(state(game), before)

    def test_swapping_labels_preserves_win_rule_and_maps_winner(self):
        game = CaroGame()
        for col in range(5):
            self.assertTrue(game.place_piece(7, col, 1))
            if col < 4:
                self.assertTrue(game.place_piece(14, col * 2, 2))
        view = view_for_player(game, 1)
        self.assertEqual(view.winner, 2)
        self.assertTrue(view.check_win(7, 4))
        self.assertEqual(view.get_legal_moves(2), [])

    def test_benchmark_rejects_unbalanced_game_count(self):
        for games in (0, -2, 1, 3, True, 2.0):
            with self.subTest(games=games):
                with self.assertRaises(ValueError):
                    run_benchmark(games)

    def test_two_game_protocol_and_results_are_reproducible(self):
        first = run_benchmark(games=2, seed=7)
        second = run_benchmark(games=2, seed=7)
        self.assertEqual(first["games"], second["games"])
        self.assertEqual(first["by_first_player"], second["by_first_player"])
        self.assertEqual(first["illegal_moves"], 0)
        self.assertEqual(first["config"]["base_seed"], 7)
        self.assertEqual([game["first"] for game in first["games"]], ["heuristic", "random"])
        self.assertEqual([game["random_seed"] for game in first["games"]], [7, 7])
        for name in ("heuristic", "random"):
            stats = first["summary"][name]
            self.assertEqual(stats["wins"] + stats["losses"] + stats["draws"], 2)
            self.assertGreater(stats["moves"], 0)
            self.assertGreaterEqual(stats["max_ms"], stats["average_ms"])
        for record in first["games"]:
            # Phat lai toan bo lich su qua API that, xac minh ket qua da ghi.
            game = CaroGame()
            for player, row, col in record["moves"]:
                self.assertTrue(game.place_piece(row, col, player))
            self.assertEqual(game.is_draw, record["draw"])
            expected = record["first"] if game.winner == 1 else (
                "random" if record["first"] == "heuristic" else "heuristic"
            ) if game.winner == 2 else None
            self.assertEqual(record["winner"], expected)

    def test_invalid_ai_move_stops_benchmark_instead_of_retrying(self):
        bad_ai = Mock()
        bad_ai.choose_move.return_value = (-1, 0)
        with patch("benchmark_ai.create_ai", return_value=bad_ai):
            with self.assertRaisesRegex(RuntimeError, "Nuoc bat hop le"):
                run_benchmark(games=2)
        bad_ai.choose_move.assert_called_once()

    def test_ai_state_mutation_stops_benchmark(self):
        bad_ai = Mock()

        def mutate(view):
            view.board[0][0] = 2
            return (0, 1)

        bad_ai.choose_move.side_effect = mutate
        with patch("benchmark_ai.create_ai", return_value=bad_ai):
            with self.assertRaisesRegex(RuntimeError, "thay doi trang thai"):
                run_benchmark(games=2)

    def test_ai03_openings_are_legal_nonterminal_and_even_length(self):
        self.assertEqual(len(AI03_OPENINGS), 10)
        self.assertEqual(len(set(AI03_OPENINGS)), 10)
        for opening in AI03_OPENINGS:
            game = CaroGame()
            self.assertEqual(len(opening) % 2, 0)
            for row, col in opening:
                self.assertTrue(game.place_piece(row, col, game.current_player))
                self.assertIsNone(game.winner)
                self.assertFalse(game.is_draw)

    def test_minimax_benchmark_records_search_stats_p95_and_fixed_openings(self):
        settings = SearchConfig(max_depth=1, candidate_limit=2, target_time_ms=None, time_budget_ms=None)
        progress = Mock()
        report = run_benchmark(4, seed=7, first_ai="minimax", second_ai="random",
                               search_config=settings, openings=AI03_OPENINGS[:2], progress=progress)
        self.assertEqual(report["illegal_moves"], 0)
        self.assertEqual([r["opening_id"] for r in report["games"]], [0, 0, 1, 1])
        self.assertEqual([r["first"] for r in report["games"]], ["minimax", "random"] * 2)
        self.assertEqual(progress.call_count, 4)
        self.assertEqual([call.args[0] for call in progress.call_args_list], [1, 2, 3, 4])
        total_opening = 0
        for record in report["games"]:
            game = CaroGame()
            opening = AI03_OPENINGS[record["opening_id"]]
            self.assertEqual(record["opening_plies"], len(opening))
            total_opening += len(opening)
            self.assertEqual([tuple(move[1:]) for move in record["moves"][:len(opening)]], list(opening))
            for player, row, col in record["moves"]:
                self.assertTrue(game.place_piece(row, col, player))
        self.assertEqual(len(report["move_metrics"]), sum(len(r["moves"]) for r in report["games"]) - total_opening)
        searches = [m["search"] for m in report["move_metrics"] if m["algorithm"] == "minimax"]
        stats = report["search_summary"]["minimax"]
        self.assertEqual(stats["moves"], len(searches))
        self.assertEqual(sum(stats["completed_depth_histogram"].values()), len(searches))
        self.assertEqual(stats["timeout_count"], 0)
        self.assertEqual(report["config"]["search_config"]["candidate_limit"], 2)
        for name in ("minimax", "random"):
            durations = sorted(m["duration_ms"] for m in report["move_metrics"] if m["algorithm"] == name)
            # Nearest-rank P95, tinh bang so nguyen de doc lap voi ham do.
            index = (95 * len(durations) + 99) // 100 - 1
            self.assertEqual(report["summary"][name]["p95_ms"], durations[index])
            self.assertEqual(report["summary"][name]["moves"], len(durations))

    def test_invalid_benchmark_algorithms_and_openings_are_rejected(self):
        for first, second in (("minimax", "minimax"), ("unknown", "random")):
            with self.assertRaises(ValueError):
                run_benchmark(2, first_ai=first, second_ai=second)
        for openings in ([], [((7, 7), (7, 7))]):
            with self.assertRaises(ValueError):
                run_benchmark(2, openings=openings)


if __name__ == "__main__":
    unittest.main(verbosity=2)
