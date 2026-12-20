"""Kiem thu Hard tren the co that va cay nho co gia tri biet truoc."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import random
import unittest
from unittest.mock import patch

from ai import BaseAI, MATE_SCORE, MinimaxAI, SearchConfig, SearchTimeout, create_ai
from game import CaroGame


def config(**changes):
    return replace(SearchConfig(target_time_ms=None, time_budget_ms=None), **changes)


def position(own=(), opponent=(), player=2):
    game = CaroGame()
    game.current_player = player
    for side, cells in ((player, own), (3 - player, opponent)):
        for row, col in cells:
            if game.board[row][col]:
                raise ValueError("Fixture trung o")
            game.board[row][col] = side
    return game


def state(game):
    return (game.size, deepcopy(game.board), game.current_player, game.winner, game.is_draw)


class ManualClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ScriptedAI(MinimaxAI):
    """Cay nhi phan co dinh: moi ply chon cot 0/1 tren hang 0, 1, 2.

    Van dung place_piece va undo that. Chi thay tap ung vien va diem la,
    de tach tinh dung cua de quy/pruning khoi chat luong heuristic caro.
    """

    def __init__(self, leaves=None, **kwargs):
        super().__init__(**kwargs)
        self.leaves = leaves or [7, 9, 3, 5, 6, 8, 4, 10]

    def path(self, game):
        result = []
        for row in range(3):
            for col in (0, 1):
                if game.board[row][col]:
                    result.append(col)
        return tuple(result)

    def _generate_candidates(self, simulation, *, check_time=True):
        if check_time:
            self._check_time()
        row = len(self.path(simulation))
        result = [(row, 0), (row, 1)]
        self.last_stats.candidates_generated += len(result)
        return result

    def evaluate_board(self, game):
        path = self.path(game)
        if len(path) == 1:
            return 100 if path[0] == 0 else 0
        if len(path) == 2:
            return {(0, 0): 9, (0, 1): 5, (1, 0): 8, (1, 1): 10}[path]
        index = path[0] * 4 + path[1] * 2 + path[2]
        return self.leaves[index]


class TerminalTreeAI(ScriptedAI):
    def __init__(self, outcomes, **kwargs):
        super().__init__(**kwargs)
        self.outcomes = outcomes

    @contextmanager
    def _play(self, simulation, move):
        with super()._play(simulation, move):
            path = self.path(simulation)
            if path in self.outcomes:
                simulation.winner = self.outcomes[path]
            yield


class MinimaxTacticsTests(unittest.TestCase):
    def test_hard_factory_and_configuration(self):
        settings = config(max_depth=2, candidate_limit=4)
        ai = create_ai("hard", search_config=settings, player=1)
        self.assertIsInstance(ai, MinimaxAI)
        self.assertIsInstance(ai, BaseAI)
        self.assertIs(ai.config, settings)
        self.assertEqual(ai.player, 1)

    def test_immediate_win_and_block_in_all_directions_for_both_players(self):
        for player in (1, 2):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                for winning in (True, False):
                    with self.subTest(player=player, direction=(dr, dc), winning=winning):
                        line = [(5 + i * dr, 5 + i * dc) for i in range(4)]
                        end = [(5 - dr, 5 - dc)]
                        game = position(line if winning else end, end if winning else line, player)
                        ai = MinimaxAI(player=player, config=config(candidate_limit=1, candidate_radius=1))
                        move = ai.choose_move(game)
                        self.assertEqual(move, (5 + 4 * dr, 5 + 4 * dc))
                        self.assertTrue(game.place_piece(*move, player))
                        self.assertEqual(game.winner, player if winning else None)

    def test_win_has_priority_over_defense(self):
        game = position(
            [(4, c) for c in range(1, 5)] + [(10, 0)],
            [(10, c) for c in range(1, 5)] + [(4, 0)],
        )
        self.assertEqual(MinimaxAI(config=config(candidate_limit=1)).choose_move(game), (4, 5))

    def test_bridge_and_overline_follow_core_win_rule(self):
        game = position([(7, c) for c in (3, 4, 6, 7, 8)], [(7, 2), (7, 9)])
        move = MinimaxAI(config=config()).choose_move(game)
        self.assertEqual(move, (7, 5))
        self.assertTrue(game.place_piece(*move, 2))
        self.assertEqual(game.winner, 2)

    def test_fork_is_proven_at_three_plies(self):
        game = position([(7, c) for c in (5, 6, 8)] + [(r, 7) for r in (5, 6, 8)])
        shallow = MinimaxAI(config=config(max_depth=1))
        deep = MinimaxAI(config=config(max_depth=3))
        shallow.choose_move(game)
        move = deep.choose_move(game)
        self.assertEqual(move, (7, 7))
        self.assertLess(abs(shallow.last_stats.decision_value), MATE_SCORE / 2)
        self.assertEqual(deep.last_stats.completed_depth, 3)
        self.assertEqual(deep.last_stats.decision_value, MATE_SCORE - 3)
        self.assertTrue(game.place_piece(*move, 2))
        # Hai (hoac nhieu hon) o thang rieng biet: MIN chan mot van con o khac.
        wins = deep._immediate_wins(deepcopy(game), game.get_legal_moves(1), 2, False)
        self.assertGreaterEqual(len(wins), 2)

    def test_defends_against_opponent_fork_within_search_horizon(self):
        game = position(opponent=[(7, c) for c in (5, 6, 8)] + [(r, 7) for r in (5, 6, 8)])
        ai = MinimaxAI(config=config(max_depth=3))
        self.assertEqual(ai.choose_move(game), (7, 7))
        # Neu cho phe 1 lay tam, se tao it nhat hai nuoc thang tuc thoi.
        simulation = deepcopy(game)
        simulation.current_player = 1
        self.assertTrue(simulation.place_piece(7, 7, 1))
        self.assertGreaterEqual(len(ai._immediate_wins(simulation, simulation.get_legal_moves(2), 1, False)), 2)

    def test_tactical_moves_are_not_limited_by_candidate_count(self):
        for side in (1, 2):
            with self.subTest(side=side):
                cells = [(0, c) for c in range(4)] + [(14, c) for c in range(11, 15)]
                game = position(cells if side == 2 else (), cells if side == 1 else ())
                ai = MinimaxAI(config=config(candidate_limit=1, candidate_radius=1))
                self.assertEqual(set(ai._generate_candidates(game)), {(0, 4), (14, 10)})
                self.assertEqual(ai.last_stats.candidates_generated, 2)

    def test_all_legal_cells_are_scanned_for_both_sides_before_limiting(self):
        game = position([(7, 7)])
        legal = set(game.get_legal_moves(2))
        original = CaroGame.check_win
        observed = []

        def observe(simulation, row, col):
            observed.append((simulation.board[row][col], row, col))
            return original(simulation, row, col)

        ai = MinimaxAI(config=config(candidate_limit=1, candidate_radius=1))
        with patch.object(CaroGame, "check_win", autospec=True, side_effect=observe):
            candidates = ai._generate_candidates(deepcopy(game))
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(observed), 2 * len(legal))
        self.assertEqual(set(observed), {(p, r, c) for p in (1, 2) for r, c in legal})

    def test_regular_candidates_respect_radius_and_limit(self):
        game = position([(7, 7)])
        ai = MinimaxAI(config=config(candidate_limit=3, candidate_radius=1))
        candidates = ai._generate_candidates(game)
        self.assertEqual(len(candidates), 3)
        self.assertTrue(all(max(abs(r - 7), abs(c - 7)) <= 1 for r, c in candidates))
        self.assertNotIn((7, 7), candidates)


class MinimaxAlgorithmTests(unittest.TestCase):
    def test_max_and_min_alternate_with_fixed_ai_perspective(self):
        for player in (1, 2):
            with self.subTest(player=player):
                game = position(opponent=[(14, 14)], player=player)
                ai = ScriptedAI(player=player, config=config())
                self.assertEqual(ai.choose_move(game), (0, 1))
                # min(max(7,9),max(3,5))=5; min(max(6,8),max(4,10))=8.
                self.assertEqual(ai.last_stats.decision_value, 8)
                self.assertEqual(ai.last_stats.completed_depth, 3)
                greedy = ScriptedAI(player=player, config=config(max_depth=1))
                self.assertEqual(greedy.choose_move(game), (0, 0))

    def test_alpha_beta_matches_plain_minimax_on_fixed_trees_including_ties(self):
        leaves_sets = [[5] * 8, [7, 9, 3, 5, 6, 8, 4, 10]]
        rng = random.Random(20261209)
        leaves_sets += [[rng.randrange(-20, 21) for _ in range(8)] for _ in range(10)]
        cuts = saved_nodes = 0
        for leaves in leaves_sets:
            with self.subTest(leaves=leaves):
                game = position(opponent=[(14, 14)])
                plain = ScriptedAI(leaves, config=config(use_alpha_beta=False))
                pruned = ScriptedAI(leaves, config=config(use_alpha_beta=True))
                self.assertEqual(plain.choose_move(game), pruned.choose_move(game))
                values = [min(max(leaves[0:2]), max(leaves[2:4])), min(max(leaves[4:6]), max(leaves[6:8]))]
                self.assertEqual(plain.last_stats.decision_value, max(values))
                self.assertEqual(pruned.last_stats.decision_value, max(values))
                self.assertLessEqual(pruned.last_stats.nodes_visited, plain.last_stats.nodes_visited)
                self.assertLessEqual(pruned.last_stats.nodes_evaluated, plain.last_stats.nodes_evaluated)
                self.assertEqual(plain.last_stats.alpha_beta_cutoffs, 0)
                cuts += pruned.last_stats.alpha_beta_cutoffs
                saved_nodes += plain.last_stats.nodes_visited - pruned.last_stats.nodes_visited
        self.assertGreater(cuts, 0)
        self.assertGreater(saved_nodes, 0)

    def test_alpha_beta_matches_plain_on_real_candidate_trees(self):
        for own, opponent in [([(7, 7)], [(6, 6)]), ([(7, 6), (7, 7)], [(5, 6), (6, 6)])]:
            with self.subTest(own=own):
                game = position(own, opponent)
                before = state(game)
                plain = MinimaxAI(config=config(max_depth=2, candidate_limit=4, use_alpha_beta=False))
                pruned = MinimaxAI(config=config(max_depth=2, candidate_limit=4, use_alpha_beta=True))
                self.assertEqual(plain._generate_candidates(deepcopy(game)), pruned._generate_candidates(deepcopy(game)))
                self.assertEqual(plain.choose_move(game), pruned.choose_move(game))
                self.assertEqual(plain.last_stats.completed_depth, pruned.last_stats.completed_depth)
                self.assertEqual(plain.last_stats.decision_value, pruned.last_stats.decision_value)
                self.assertLessEqual(pruned.last_stats.nodes_visited, plain.last_stats.nodes_visited)
                self.assertEqual(state(game), before)

    def test_prefers_earlier_win(self):
        outcomes = {(0,): 2}
        outcomes.update({(1, a, b): 2 for a in (0, 1) for b in (0, 1)})
        ai = TerminalTreeAI(outcomes, config=config())
        self.assertEqual(ai.choose_move(position(opponent=[(14, 14)])), (0, 0))
        self.assertEqual(ai.last_stats.decision_value, MATE_SCORE - 1)

    def test_delays_unavoidable_loss(self):
        outcomes = {(0,): 1}
        outcomes.update({(1, a, b): 1 for a in (0, 1) for b in (0, 1)})
        ai = TerminalTreeAI(outcomes, config=config())
        self.assertEqual(ai.choose_move(position(opponent=[(14, 14)])), (0, 1))
        self.assertEqual(ai.last_stats.decision_value, -MATE_SCORE + 3)

    def test_terminal_win_loss_draw_in_search_tree(self):
        ai = MinimaxAI(config=config())
        game = position()
        for winner, expected in ((2, MATE_SCORE - 3), (1, -MATE_SCORE + 3)):
            game.winner = winner
            self.assertEqual(ai._search(game, 2, float("-inf"), float("inf"), 3), expected)
        game.winner = None
        game.is_draw = True
        self.assertEqual(ai._search(game, 2, float("-inf"), float("inf"), 3), 0)

    def test_board_evaluation_counts_runs_once_and_does_not_depend_on_turn(self):
        game = position([(7, 6), (7, 7), (7, 8)])
        ai = MinimaxAI(config=config())
        # Mot chuoi 3 mo:1000; ba quan, moi quan co 3 huong don:9.
        self.assertEqual(ai.evaluate_board(game), 1009)
        game.current_player = 1
        self.assertEqual(ai.evaluate_board(game), 1009)
        self.assertAlmostEqual(MinimaxAI(player=1).evaluate_board(game), -1.2 * 1009)
        self.assertGreater(MATE_SCORE - 225, abs(ai.evaluate_board(game)))


class MinimaxStateAndTimeTests(unittest.TestCase):
    def test_empty_board_center_and_wrong_turn(self):
        game = CaroGame()
        self.assertIsNone(MinimaxAI().choose_move(game))
        self.assertEqual(MinimaxAI(player=1).choose_move(game), (7, 7))
        self.assertEqual(MinimaxAI().choose_move(position()), (7, 7))

    def test_terminal_flags_and_full_board_return_none(self):
        for winner, draw in ((1, False), (2, False), (None, True)):
            game = position()
            game.winner, game.is_draw = winner, draw
            before = state(game)
            self.assertIsNone(MinimaxAI().choose_move(game))
            self.assertEqual(state(game), before)
        game = position()
        game.board = [[1 if (r + c // 2) % 2 == 0 else 2 for c in range(15)] for r in range(15)]
        self.assertIsNone(MinimaxAI().choose_move(game))

    def test_only_one_empty_cell_for_both_players(self):
        for player in (1, 2):
            game = position(player=player)
            game.board = [[1 if (r + c // 2) % 2 == 0 else 2 for c in range(15)] for r in range(15)]
            game.board[14][14] = 0
            before = state(game)
            ai = MinimaxAI(player=player, config=config())
            self.assertEqual(ai.choose_move(game), (14, 14))
            self.assertEqual(state(game), before)
            self.assertTrue(game.place_piece(14, 14, player))
            self.assertTrue(game.winner is not None or game.is_draw)
            self.assertEqual(ai.last_stats.decision_value, MATE_SCORE - 1 if game.winner else 0)

    def test_search_and_cutoffs_restore_all_state_and_object_identity(self):
        game = position([(7, 7)], [(6, 6)])
        before = state(game)
        board, rows = game.board, game.board[:]
        ai = MinimaxAI(config=config(max_depth=2, candidate_limit=4))
        move = ai.choose_move(game)
        self.assertTrue(game.is_valid_move(*move, 2))
        self.assertEqual(state(game), before)
        self.assertIs(game.board, board)
        for actual, original in zip(game.board, rows):
            self.assertIs(actual, original)
        simulation = deepcopy(game)
        simulation.current_player = 1
        sim_before = state(simulation)
        ai._search(simulation, 1, 10**9, 10**9 + 1, 1)
        self.assertGreater(ai.last_stats.alpha_beta_cutoffs, 0)
        self.assertEqual(state(simulation), sim_before)

    def test_zero_budget_returns_valid_tactical_fallback(self):
        game = position(opponent=[(0, c) for c in range(4)])
        before = state(game)
        ai = MinimaxAI(config=config(time_budget_ms=0))
        self.assertEqual(ai.choose_move(game), (0, 4))
        self.assertEqual(ai.last_stats.completed_depth, 0)
        self.assertEqual(ai.last_stats.timeout_count, 1)
        self.assertIsNone(ai.last_stats.decision_value)
        self.assertEqual(state(game), before)

    def test_tiny_budget_returns_legal_regular_fallback_for_both_players(self):
        for player in (1, 2):
            with self.subTest(player=player):
                game = position(opponent=[(7, 7)], player=player)
                before = state(game)
                ticks = iter([0.0, 1.0, 1.0])
                ai = MinimaxAI(player=player, config=config(time_budget_ms=0.001), clock=lambda: next(ticks))
                move = ai.choose_move(game)
                self.assertTrue(game.is_valid_move(*move, player))
                self.assertEqual(ai.last_stats.completed_depth, 0)
                self.assertEqual(ai.last_stats.timeout_count, 1)
                self.assertEqual(state(game), before)

    def test_timeout_inside_branch_restores_simulation_and_real_game(self):
        game = position([(7, 7)])
        before = state(game)
        simulation = deepcopy(game)
        clock = ManualClock()
        ai = MinimaxAI(config=config(time_budget_ms=1), clock=clock)
        original = ai.evaluate_board

        def slow_evaluation(view):
            clock.now = 1
            return original(view)

        with patch("ai.deepcopy", return_value=simulation), patch.object(ai, "evaluate_board", side_effect=slow_evaluation):
            move = ai.choose_move(game)
        self.assertTrue(game.is_valid_move(*move, 2))
        self.assertEqual(ai.last_stats.completed_depth, 0)
        self.assertEqual(ai.last_stats.timeout_count, 1)
        self.assertEqual(state(game), before)
        self.assertEqual(state(simulation), before)

    def test_timeout_keeps_last_completed_iteration(self):
        game = position([(7, 7)])
        before = state(game)
        simulation = deepcopy(game)
        clock = ManualClock()
        ai = MinimaxAI(config=config(time_budget_ms=1), clock=clock)
        original_generate, original_root = ai._generate_candidates, ai._search_root
        completed = []

        def generate(view, *, check_time=True):
            if check_time:
                clock.now = 1
            return original_generate(view, check_time=check_time)

        def root(view, candidates, depth):
            result = original_root(view, candidates, depth)
            completed.append((depth, result))
            return result

        with patch("ai.deepcopy", return_value=simulation), patch.object(ai, "_generate_candidates", side_effect=generate), patch.object(ai, "_search_root", side_effect=root):
            move = ai.choose_move(game)
        self.assertEqual([depth for depth, result in completed], [1])
        self.assertEqual(move, completed[0][1][1])
        self.assertEqual(ai.last_stats.decision_value, completed[0][1][0])
        self.assertEqual(ai.last_stats.completed_depth, 1)
        self.assertEqual(ai.last_stats.timeout_count, 1)
        self.assertEqual(state(simulation), before)
        self.assertEqual(state(game), before)

    def test_exception_during_simulation_restores_state(self):
        simulation = position([(7, 7)])
        before = state(simulation)
        ai = MinimaxAI()
        with patch.object(simulation, "check_win", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                with ai._play(simulation, (6, 6)):
                    self.fail("Khong duoc vao nhanh khi place_piece loi")
        self.assertEqual(state(simulation), before)

    def test_target_time_stops_between_complete_iterations(self):
        ai = MinimaxAI(config=config(target_time_ms=0))
        self.assertIsNotNone(ai.choose_move(position([(7, 7)])))
        self.assertEqual(ai.last_stats.completed_depth, 1)
        self.assertEqual(ai.last_stats.stop_reason, "target_time")
        self.assertEqual(ai.last_stats.timeout_count, 0)

    def test_stats_are_reset_and_do_not_change_decision(self):
        ai = MinimaxAI(config=config(max_depth=2, candidate_limit=4))
        game = position([(7, 7)], [(6, 6)])
        move = ai.choose_move(game)
        stats = ai.last_stats
        self.assertGreaterEqual(stats.nodes_visited, stats.nodes_evaluated)
        self.assertGreater(stats.nodes_evaluated, 0)
        self.assertEqual(stats.completed_depth, 2)
        self.assertEqual(stats.candidate_count, 4)
        self.assertGreaterEqual(stats.candidates_generated, 4)
        stats.nodes_visited = 999999999
        self.assertEqual(ai.choose_move(game), move)
        self.assertLess(ai.last_stats.nodes_visited, 999999999)
        self.assertIsNone(ai.choose_move(CaroGame()))
        self.assertEqual(ai.last_stats.nodes_visited, 0)
        self.assertEqual(ai.last_stats.completed_depth, 0)

    def test_ai_works_after_reset(self):
        game = position([(7, c) for c in range(3, 7)], [(7, 2)])
        ai = MinimaxAI(config=config(max_depth=2, candidate_limit=4))
        self.assertTrue(game.place_piece(*ai.choose_move(game), 2))
        self.assertEqual(game.winner, 2)
        game.reset()
        self.assertIsNone(ai.choose_move(game))
        self.assertTrue(game.place_piece(7, 7, 1))
        self.assertTrue(game.place_piece(*ai.choose_move(game), 2))

    def test_invalid_configuration_is_rejected(self):
        for settings in (
            {"max_depth": 0}, {"candidate_limit": True}, {"candidate_radius": -1},
            {"time_budget_ms": -1}, {"time_budget_ms": float("nan")},
            {"target_time_ms": float("inf")}, {"use_alpha_beta": 1},
        ):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    SearchConfig(**settings)
        for player in (0, 3, True, 1.0):
            with self.assertRaises(ValueError):
                MinimaxAI(player=player)


if __name__ == "__main__":
    unittest.main(verbosity=2)
