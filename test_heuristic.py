"""Tinh huong chien thuat duoc dung rieng, khong phu thuoc lich su van co."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from ai import BaseAI, HeuristicAI, create_ai
from game import CaroGame
from main import play_ai_turn


DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def position(own=(), opponent=()):
    game = CaroGame()
    game.current_player = 2
    for player, cells in ((2, own), (1, opponent)):
        for row, col in cells:
            if game.board[row][col] != 0:
                raise ValueError("Fixture trung o")
            game.board[row][col] = player
    return game


def state(game):
    return (game.size, deepcopy(game.board), game.current_player, game.winner, game.is_draw)


class HeuristicTacticsTests(unittest.TestCase):
    def setUp(self):
        self.ai = HeuristicAI()

    def assert_no_existing_win(self, game):
        for row in range(15):
            for col in range(15):
                self.assertFalse(game.check_win(row, col))

    def test_normal_factory_uses_common_interface(self):
        self.assertIsInstance(create_ai("normal"), HeuristicAI)
        self.assertIsInstance(create_ai("normal"), BaseAI)

    def test_immediate_win_in_all_four_directions(self):
        for dr, dc in DIRECTIONS:
            with self.subTest(direction=(dr, dc)):
                own = [(5 + i * dr, 5 + i * dc) for i in range(4)]
                game = position(own, [(5 - dr, 5 - dc)])
                self.assert_no_existing_win(game)
                move = self.ai.choose_move(game)
                self.assertEqual(move, (5 + 4 * dr, 5 + 4 * dc))
                self.assertTrue(game.place_piece(*move, 2))
                self.assertEqual(game.winner, 2)

    def test_block_immediate_win_in_all_four_directions(self):
        for dr, dc in DIRECTIONS:
            with self.subTest(direction=(dr, dc)):
                opponent = [(5 + i * dr, 5 + i * dc) for i in range(4)]
                game = position([(5 - dr, 5 - dc)], opponent)
                self.assert_no_existing_win(game)
                move = self.ai.choose_move(game)
                self.assertEqual(move, (5 + 4 * dr, 5 + 4 * dc))
                self.assertTrue(game.place_piece(*move, 2))
                remaining = self.ai._winning_moves(deepcopy(game), game.get_legal_moves(1), 1)
                self.assertEqual(remaining, [])

    def test_win_has_priority_over_block_and_scoring(self):
        game = position(
            own=[(4, c) for c in range(1, 5)] + [(10, 0)],
            opponent=[(10, c) for c in range(1, 5)] + [(4, 0)],
        )
        with patch.object(self.ai, "_score_move", return_value=-10**20):
            self.assertEqual(self.ai.choose_move(game), (4, 5))

    def test_forced_block_has_priority_over_scoring(self):
        game = position([(10, 0)], [(10, c) for c in range(1, 5)])
        with patch.object(self.ai, "_score_move", return_value=-10**20):
            self.assertEqual(self.ai.choose_move(game), (10, 5))

    def test_bridging_two_segments_wins_even_with_both_ends_blocked(self):
        for dr, dc in DIRECTIONS:
            for length in (5, 6):
                with self.subTest(direction=(dr, dc), length=length):
                    own = [(4 + i * dr, 8 + i * dc) for i in range(length) if i != 2]
                    blockers = [(4 - dr, 8 - dc), (4 + length * dr, 8 + length * dc)]
                    game = position(own, blockers)
                    self.assert_no_existing_win(game)
                    move = self.ai.choose_move(game)
                    self.assertEqual(move, (4 + 2 * dr, 8 + 2 * dc))
                    self.assertTrue(game.place_piece(*move, 2))
                    self.assertEqual(game.winner, 2)

    def test_block_opponent_bridging_win(self):
        game = position([(7, 3), (7, 9)], [(7, c) for c in (4, 5, 7, 8)])
        self.assertEqual(self.ai.choose_move(game), (7, 6))

    def test_create_open_four_instead_of_one_ended_four(self):
        game = position([(7, c) for c in (4, 5, 6)] + [(3, c) for c in (0, 1, 2)])
        self.assertEqual(self.ai.choose_move(game), (7, 7))
        simulation = deepcopy(game)
        simulation.board[7][7] = 2
        self.assertFalse(simulation.check_win(7, 7))
        self.assertEqual(self.ai._score_line(simulation, 7, 7, 0, 1), 100_000)

    def test_defense_factor_prefers_blocking_equal_opponent_potential(self):
        game = position([(5, c) for c in (4, 5, 6)], [(9, c) for c in (4, 5, 6)])
        self.assertEqual(self.ai.choose_move(game), (9, 7))

    def test_edge_and_corner_wins(self):
        lines = [
            ([(0, i) for i in range(4)], (0, 4)),
            ([(14, 14 - i) for i in range(4)], (14, 10)),
            ([(i, i) for i in range(4)], (4, 4)),
            ([(i, 14 - i) for i in range(4)], (4, 10)),
        ]
        for cells, expected in lines:
            with self.subTest(expected=expected):
                game = position(cells)
                self.assertEqual(self.ai.choose_move(game), expected)

    def test_every_legal_cell_is_checked_for_both_sides(self):
        game = position(opponent=[(0, c) for c in range(4)] + [(14, c) for c in range(11, 15)])
        moves = game.get_legal_moves(2)
        observed = []
        original = CaroGame.check_win

        def observe(simulation, row, col):
            self.assertIsNot(simulation, game)
            observed.append((simulation.board[row][col], row, col))
            return original(simulation, row, col)

        with patch.object(CaroGame, "check_win", autospec=True, side_effect=observe):
            self.assertIn(self.ai.choose_move(game), ((0, 4), (14, 10)))
        self.assertEqual(len(observed), 2 * len(moves))
        self.assertEqual(set(observed), {(p, r, c) for p in (1, 2) for r, c in moves})

    def test_entire_board_is_checked_even_after_finding_own_win(self):
        game = position(own=[(0, c) for c in range(4)] + [(14, c) for c in range(11, 15)])
        moves = game.get_legal_moves(2)
        original = CaroGame.check_win
        with patch.object(CaroGame, "check_win", autospec=True, side_effect=original) as check:
            self.assertIn(self.ai.choose_move(game), ((0, 4), (14, 10)))
        self.assertEqual(check.call_count, len(moves))
        self.assertEqual({(call.args[1], call.args[2]) for call in check.call_args_list}, set(moves))

    def test_two_lines_sharing_one_winning_cell_can_be_blocked(self):
        game = position(
            [(7, 2), (2, 7)],
            [(7, c) for c in range(3, 7)] + [(r, 7) for r in range(3, 7)],
        )
        threats = self.ai._winning_moves(deepcopy(game), game.get_legal_moves(2), 1)
        self.assertEqual(threats, [(7, 7)])
        self.assertEqual(self.ai.choose_move(game), (7, 7))
        self.assertTrue(game.place_piece(7, 7, 2))
        self.assertEqual(self.ai._winning_moves(deepcopy(game), game.get_legal_moves(1), 1), [])

    def test_distinct_threats_remain_after_blocking_one(self):
        game = position(
            [(3, 1), (11, 7)],
            [(3, c) for c in range(2, 6)] + [(11, c) for c in range(8, 12)],
        )
        threats = self.ai._winning_moves(deepcopy(game), game.get_legal_moves(2), 1)
        self.assertEqual(set(threats), {(3, 6), (11, 12)})
        move = self.ai.choose_move(game)
        self.assertIn(move, threats)
        self.assertTrue(game.place_piece(*move, 2))
        remaining = self.ai._winning_moves(deepcopy(game), game.get_legal_moves(1), 1)
        self.assertEqual(set(remaining), set(threats) - {move})
        self.assertTrue(game.place_piece(*remaining[0], 1))
        self.assertEqual(game.winner, 1)

    def test_open_four_has_two_wins_and_cannot_be_fully_blocked(self):
        game = position(opponent=[(7, c) for c in range(5, 9)])
        threats = self.ai._winning_moves(deepcopy(game), game.get_legal_moves(2), 1)
        self.assertEqual(threats, [(7, 4), (7, 9)])
        self.assertEqual(self.ai.choose_move(game), (7, 9))
        self.assertTrue(game.place_piece(7, 9, 2))
        self.assertTrue(game.place_piece(7, 4, 1))
        self.assertEqual(game.winner, 1)


class HeuristicEvaluationTests(unittest.TestCase):
    def test_weight_table_all_directions_and_open_ends(self):
        expected = {
            (1, 0): 0, (1, 1): 0, (1, 2): 1,
            (2, 0): 0, (2, 1): 10, (2, 2): 50,
            (3, 0): 0, (3, 1): 100, (3, 2): 1_000,
            (4, 0): 0, (4, 1): 10_000, (4, 2): 100_000,
        }
        ai = HeuristicAI()
        for dr, dc in DIRECTIONS:
            for length in range(1, 7):
                for open_ends in (0, 1, 2):
                    with self.subTest(direction=(dr, dc), length=length, open_ends=open_ends):
                        game = position([(4 + i * dr, 8 + i * dc) for i in range(length)])
                        if open_ends < 2:
                            game.board[4 - dr][8 - dc] = 1
                        if open_ends == 0:
                            game.board[4 + length * dr][8 + length * dc] = 1
                        score = ai._score_line(game, 4, 8, dr, dc)
                        self.assertEqual(score, 1_000_000 if length >= 5 else expected[length, open_ends])

    def test_board_edge_counts_as_blocked_end(self):
        game = position([(0, c) for c in range(4)])
        ai = HeuristicAI()
        self.assertEqual(ai._score_line(game, 0, 0, 0, 1), 10_000)
        game.board[0][4] = 1
        self.assertEqual(ai._score_line(game, 0, 0, 0, 1), 0)
        self.assertEqual(ai._score_line(game, 0, 0, 1, 1), 0)

    def test_gap_stops_contiguous_count(self):
        game = position([(7, c) for c in (3, 4, 6, 7, 8)])
        self.assertEqual(HeuristicAI()._score_line(game, 7, 4, 0, 1), 50)

    def test_score_formula_uses_attack_plus_1_point_2_defense(self):
        ai = HeuristicAI()
        game = position()
        with patch.object(ai, "_score_for_player", side_effect=[100, 200]) as score:
            self.assertAlmostEqual(ai._score_move(game, 7, 7), 340)
        self.assertEqual([call.args[-1] for call in score.call_args_list], [2, 1])

    def test_center_then_row_then_column_break_equal_scores(self):
        ai = HeuristicAI()
        game = position()
        with patch.object(ai, "_score_move", return_value=0):
            self.assertEqual(ai._best_move(game, [(0, 0), (7, 6)]), (7, 6))
            self.assertEqual(ai._best_move(game, [(8, 7), (7, 8), (7, 6), (6, 7)]), (6, 7))
            self.assertEqual(ai._best_move(game, [(7, 8), (7, 6)]), (7, 6))


class HeuristicStateTests(unittest.TestCase):
    def test_empty_board_prefers_center_when_allowed_to_play(self):
        self.assertEqual(HeuristicAI().choose_move(position()), (7, 7))
        self.assertIsNone(HeuristicAI().choose_move(CaroGame()))

    def test_selection_is_repeatable_and_game_objects_are_unchanged(self):
        for game in (
            position([(7, 5), (7, 6)]),
            position([(7, c) for c in range(3, 7)], [(7, 2)]),
            position(opponent=[(7, c) for c in range(3, 7)]),
        ):
            with self.subTest(board=game.board):
                before = state(game)
                board = game.board
                rows = game.board[:]
                moves = [HeuristicAI().choose_move(game) for _ in range(3)]
                self.assertEqual(len(set(moves)), 1)
                self.assertEqual(state(game), before)
                self.assertIs(game.board, board)
                for actual, original in zip(game.board, rows):
                    self.assertIs(actual, original)

    def test_real_game_is_unchanged_even_if_evaluation_raises(self):
        game = position([(7, 7)])
        before = state(game)
        ai = HeuristicAI()
        with patch.object(ai, "_score_line", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                ai.choose_move(game)
        self.assertEqual(state(game), before)

    def test_occupied_cell_is_never_evaluated_or_selected(self):
        game = position([(7, 7)])
        ai = HeuristicAI()

        def score(simulation, row, col):
            self.assertEqual(simulation.board[row][col], 0)
            return 0

        with patch.object(ai, "_score_move", side_effect=score):
            move = ai.choose_move(game)
        self.assertEqual(move, (6, 7))
        self.assertTrue(game.place_piece(*move, 2))

    def test_wrong_turn_and_each_terminal_flag_block_selection(self):
        games = [CaroGame()]
        for winner in (1, 2):
            game = position()
            game.winner = winner
            games.append(game)
        game = position()
        game.is_draw = True
        games.append(game)
        for game in games:
            with self.subTest(winner=game.winner, draw=game.is_draw):
                before = state(game)
                self.assertIsNone(HeuristicAI().choose_move(game))
                self.assertEqual(state(game), before)

    def test_one_remaining_cell_and_full_board(self):
        for last in ((0, 0), (0, 14), (14, 0), (14, 14)):
            with self.subTest(last=last):
                game = position()
                game.board = [[1 if (r + c // 2) % 2 == 0 else 2 for c in range(15)] for r in range(15)]
                # Fixture co lap thuat toan: 224 nuoc that se den luot phe 1.
                game.board[last[0]][last[1]] = 0
                before = state(game)
                self.assertEqual(HeuristicAI().choose_move(game), last)
                self.assertEqual(state(game), before)
                self.assertTrue(game.place_piece(*last, 2))
        full = position()
        full.board = [[1 if (r + c // 2) % 2 == 0 else 2 for c in range(15)] for r in range(15)]
        self.assertIsNone(HeuristicAI().choose_move(full))

    def test_same_ai_works_after_reset(self):
        game = position([(7, c) for c in range(3, 7)], [(7, 2)])
        ai = create_ai("normal")
        self.assertTrue(play_ai_turn(game, ai))
        self.assertEqual(game.winner, 2)
        game.reset()
        self.assertIsNone(ai.choose_move(game))
        self.assertTrue(game.place_piece(7, 7, 1))
        self.assertTrue(play_ai_turn(game, ai))
        self.assertEqual(game.current_player, 1)
        self.assertIsNone(game.winner)


if __name__ == "__main__":
    unittest.main(verbosity=2)
