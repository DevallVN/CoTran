"""Kiem thu API nuoc di, Random AI va tich hop nguoi phe 1 / may phe 2."""

import random
import unittest
from unittest.mock import Mock, patch

from ai import BaseAI, RandomAI, create_ai
from game import CaroGame
from main import play_ai_turn


def snapshot(game):
    return (
        game.size,
        [row[:] for row in game.board],
        game.current_player,
        game.winner,
        game.is_draw,
    )


def draw_pattern():
    return [
        [1 if (row + col // 2) % 2 == 0 else 2 for col in range(15)]
        for row in range(15)
    ]


class LegalMoveAPITests(unittest.TestCase):
    def test_validation_is_read_only(self):
        game = CaroGame()
        before = snapshot(game)
        self.assertTrue(game.is_valid_move(7, 7, 1))
        for row, col, player in [
            (7, 7, 2), (-1, 0, 1), (15, 0, 1), (0, 15, 1),
            (1.0, 0, 1), (True, 0, 1), ("0", 0, 1),
            (0, 0, True), (0, 0, 1.0), (0, 0, 3),
        ]:
            with self.subTest(move=(row, col, player)):
                self.assertFalse(game.is_valid_move(row, col, player))
                self.assertEqual(snapshot(game), before)
        self.assertEqual(snapshot(game), before)
        self.assertTrue(game.place_piece(7, 7, 1))
        self.assertFalse(game.is_valid_move(7, 7, 2))

    def test_legal_moves_contain_all_and_only_empty_cells_on_correct_turn(self):
        game = CaroGame()
        self.assertEqual(game.get_legal_moves(1), [(r, c) for r in range(15) for c in range(15)])
        self.assertEqual(game.get_legal_moves(2), [])
        self.assertTrue(game.place_piece(7, 7, 1))
        before = snapshot(game)
        expected = [(r, c) for r in range(15) for c in range(15) if (r, c) != (7, 7)]
        moves = game.get_legal_moves(2)
        self.assertEqual(moves, expected)
        self.assertEqual(game.get_legal_moves(1), [])
        moves.clear()
        self.assertEqual(game.get_legal_moves(2), expected)
        self.assertEqual(snapshot(game), before)

    def test_legal_moves_reject_invalid_players(self):
        for player in (0, 3, True, 1.0, "1", None):
            with self.subTest(player=player):
                self.assertEqual(CaroGame().get_legal_moves(player), [])

    def test_place_piece_delegates_to_shared_validation(self):
        game = CaroGame()
        before = snapshot(game)
        with patch.object(game, "is_valid_move", return_value=False) as validate:
            self.assertFalse(game.place_piece(7, 7, 1))
            validate.assert_called_once_with(7, 7, 1)
        self.assertEqual(snapshot(game), before)

    def test_move_list_delegates_to_shared_validation(self):
        game = CaroGame()
        with patch.object(game, "is_valid_move", side_effect=lambda r, c, p: (r, c, p) == (14, 14, 2)) as validate:
            self.assertEqual(game.get_legal_moves(2), [(14, 14)])
            self.assertEqual(validate.call_count, 225)


class RandomAITests(unittest.TestCase):
    def setUp(self):
        self.game = CaroGame()
        self.assertTrue(self.game.place_piece(7, 7, 1))

    def assert_no_move_without_change(self, game, ai):
        before = snapshot(game)
        self.assertIsNone(ai.choose_move(game))
        self.assertEqual(snapshot(game), before)

    def test_easy_factory_and_common_interface(self):
        ai = create_ai("easy", seed=42)
        self.assertIsInstance(ai, BaseAI)
        self.assertIsInstance(ai, RandomAI)
        self.assertIsInstance(create_ai(), RandomAI)
        with self.assertRaises(TypeError):
            BaseAI()

    def test_unknown_levels_are_rejected(self):
        for level in ("unknown", "", None):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    create_ai(level)

    def test_random_move_is_empty_in_bounds_and_accepted_by_core(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                game = CaroGame()
                self.assertTrue(game.place_piece(7, 7, 1))
                move = RandomAI(seed=seed).choose_move(game)
                self.assertIsInstance(move, tuple)
                self.assertEqual(len(move), 2)
                row, col = move
                self.assertIs(type(row), int)
                self.assertIs(type(col), int)
                self.assertTrue(0 <= row < 15 and 0 <= col < 15)
                self.assertEqual(game.board[row][col], 0)
                self.assertTrue(game.place_piece(row, col, 2))

    def test_rng_receives_every_legal_cell(self):
        rng = Mock(spec=random.Random)
        rng.choice.side_effect = lambda moves: moves[-1]
        expected = [(r, c) for r in range(15) for c in range(15) if (r, c) != (7, 7)]
        self.assertEqual(RandomAI(rng=rng).choose_move(self.game), (14, 14))
        rng.choice.assert_called_once_with(expected)

    def test_ai_delegates_legality_to_game(self):
        with patch.object(self.game, "get_legal_moves", return_value=[(4, 9)]) as legal:
            self.assertEqual(RandomAI(seed=42).choose_move(self.game), (4, 9))
            legal.assert_called_once_with(2)

    def test_wrong_turn_returns_none_without_using_rng(self):
        game = CaroGame()
        rng = Mock(spec=random.Random)
        self.assert_no_move_without_change(game, RandomAI(rng=rng))
        rng.choice.assert_not_called()

    def test_only_remaining_cell_is_chosen(self):
        for last in ((0, 0), (0, 14), (14, 0), (14, 14)):
            with self.subTest(last=last):
                # Fixture co lap viec chon 1 o. Sau 224 nuoc that tren ban
                # 15x15 thi luot phai la phe 1, nen khong the dung van that.
                game = CaroGame()
                game.board = draw_pattern()
                game.board[last[0]][last[1]] = 0
                game.current_player = 2
                before = snapshot(game)
                self.assertEqual(RandomAI(seed=42).choose_move(game), last)
                self.assertEqual(snapshot(game), before)
                self.assertTrue(game.place_piece(*last, 2))

    def test_full_board_without_terminal_flags_returns_none(self):
        # Co lap ban day khoi dieu kien sai luot va is_draw.
        self.game.board = draw_pattern()
        self.assertEqual(self.game.current_player, 2)
        self.assertIsNone(self.game.winner)
        self.assertFalse(self.game.is_draw)
        rng = Mock(spec=random.Random)
        self.assert_no_move_without_change(self.game, RandomAI(rng=rng))
        rng.choice.assert_not_called()

    def test_winner_flag_alone_blocks_move_on_empty_cell_and_ai_turn(self):
        for winner in (1, 2):
            with self.subTest(winner=winner):
                game = CaroGame()
                game.current_player = 2
                game.winner = winner
                self.assert_no_move_without_change(game, RandomAI(seed=42))

    def test_draw_flag_alone_blocks_move_on_empty_board_and_ai_turn(self):
        game = CaroGame()
        game.current_player = 2
        game.is_draw = True
        self.assert_no_move_without_change(game, RandomAI(seed=42))

    def test_no_move_after_either_player_wins_through_legal_moves(self):
        for winner in (1, 2):
            with self.subTest(winner=winner):
                game = CaroGame()
                for col in range(5):
                    if winner == 2:
                        self.assertTrue(game.place_piece(14, col * 2, 1))
                    self.assertTrue(game.place_piece(7, col, winner))
                    if winner == 1 and col < 4:
                        self.assertTrue(game.place_piece(14, col * 2, 2))
                self.assertEqual(game.winner, winner)
                self.assert_no_move_without_change(game, RandomAI(seed=42))

    def test_real_one_cell_remaining_and_draw_respect_human_turn(self):
        game = CaroGame()
        pattern = draw_pattern()
        positions = {
            player: [(r, c) for r in range(15) for c in range(15) if pattern[r][c] == player]
            for player in (1, 2)
        }
        for pos1, pos2 in zip(positions[1], positions[2]):
            self.assertTrue(game.place_piece(*pos1, 1))
            self.assertTrue(game.place_piece(*pos2, 2))
        self.assertIsNone(game.winner)
        self.assertFalse(game.is_draw)
        self.assertEqual(sum(cell == 0 for row in game.board for cell in row), 1)
        self.assertEqual(game.current_player, 1)
        ai = RandomAI(seed=42)
        self.assert_no_move_without_change(game, ai)
        self.assertTrue(game.place_piece(*positions[1][-1], 1))
        self.assertTrue(game.is_draw)
        self.assert_no_move_without_change(game, ai)

    def test_choose_move_does_not_change_game(self):
        before = snapshot(self.game)
        board = self.game.board
        rows = self.game.board[:]
        ai = RandomAI(seed=42)
        for _ in range(20):
            self.assertIsNotNone(ai.choose_move(self.game))
            self.assertEqual(snapshot(self.game), before)
            self.assertIs(self.game.board, board)
            for actual, original in zip(self.game.board, rows):
                self.assertIs(actual, original)

    def test_same_ai_works_after_reset(self):
        ai = RandomAI(seed=42)
        self.assertTrue(play_ai_turn(self.game, ai))
        self.game.reset()
        self.assert_no_move_without_change(self.game, ai)
        self.assertTrue(self.game.place_piece(0, 0, 1))
        move = ai.choose_move(self.game)
        self.assertIsNotNone(move)
        self.assertTrue(self.game.place_piece(*move, 2))

    def test_same_seed_reproduces_entire_sequence(self):
        first = create_ai(seed=42)
        second = create_ai(seed=42)
        sequence1 = [first.choose_move(self.game) for _ in range(20)]
        sequence2 = [second.choose_move(self.game) for _ in range(20)]
        self.assertEqual(sequence1, sequence2)
        self.assertGreater(len(set(sequence1)), 1)

    def test_injected_generator_is_used_and_advances(self):
        rng = random.Random(123)
        expected_rng = random.Random(123)
        ai = create_ai(rng=rng)
        moves = self.game.get_legal_moves(2)
        for _ in range(20):
            self.assertEqual(ai.choose_move(self.game), expected_rng.choice(moves))
        self.assertEqual(rng.getstate(), expected_rng.getstate())

    def test_seed_and_rng_cannot_both_be_supplied(self):
        with self.assertRaises(ValueError):
            RandomAI(seed=0, rng=random.Random(0))
        with self.assertRaises(ValueError):
            create_ai(seed=0, rng=random.Random(0))

    def test_ai_does_not_change_global_random_state(self):
        before = random.getstate()
        self.assertIsNotNone(RandomAI(seed=42).choose_move(self.game))
        self.assertIsNotNone(RandomAI().choose_move(self.game))
        self.assertEqual(random.getstate(), before)

    def test_game_returns_no_moves_without_rng_choice(self):
        rng = Mock(spec=random.Random)
        with patch.object(self.game, "get_legal_moves", return_value=[]):
            self.assert_no_move_without_change(self.game, RandomAI(rng=rng))
        rng.choice.assert_not_called()


class AIIntegrationTests(unittest.TestCase):
    def test_human_is_player_one_machine_is_player_two(self):
        game = CaroGame()
        self.assertTrue(game.place_piece(7, 7, 1))
        ai = Mock(spec=BaseAI)
        ai.choose_move.return_value = (7, 8)
        with patch.object(game, "place_piece", wraps=game.place_piece) as place:
            self.assertTrue(play_ai_turn(game, ai))
            place.assert_called_once_with(7, 8, 2)
        ai.choose_move.assert_called_once_with(game)
        self.assertEqual(game.board[7][7], 1)
        self.assertEqual(game.board[7][8], 2)
        self.assertEqual(game.current_player, 1)

    def test_no_ai_move_does_not_call_place_piece(self):
        game = CaroGame()
        before = snapshot(game)
        with patch.object(game, "place_piece", wraps=game.place_piece) as place:
            self.assertFalse(play_ai_turn(game, RandomAI(seed=42)))
            place.assert_not_called()
        self.assertEqual(snapshot(game), before)

    def test_core_rejects_invalid_strategy_move(self):
        for move in ((7, 7), (-1, 0), (15, 0)):
            with self.subTest(move=move):
                game = CaroGame()
                self.assertTrue(game.place_piece(7, 7, 1))
                before = snapshot(game)
                ai = Mock(spec=BaseAI)
                ai.choose_move.return_value = move
                self.assertFalse(play_ai_turn(game, ai))
                self.assertEqual(snapshot(game), before)

    def test_one_hundred_automated_games_have_no_illegal_moves(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                human_rng = random.Random(seed)
                ai = RandomAI(seed=seed + 1000)
                game = CaroGame()
                moves_played = 0
                while game.winner is None and not game.is_draw:
                    self.assertLess(moves_played, 225)
                    if game.current_player == 1:
                        self.assertIsNone(ai.choose_move(game))
                        empty = [(r, c) for r in range(15) for c in range(15) if game.board[r][c] == 0]
                        self.assertTrue(game.place_piece(*human_rng.choice(empty), 1))
                    else:
                        before = snapshot(game)
                        move = ai.choose_move(game)
                        self.assertEqual(snapshot(game), before)
                        self.assertIsNotNone(move)
                        row, col = move
                        self.assertTrue(0 <= row < 15 and 0 <= col < 15)
                        self.assertEqual(game.board[row][col], 0)
                        self.assertTrue(game.place_piece(row, col, 2))
                    moves_played += 1
                    self.assertEqual(sum(cell != 0 for row in game.board for cell in row), moves_played)
                self.assertTrue(game.winner in (1, 2) or game.is_draw)
                before = snapshot(game)
                self.assertFalse(play_ai_turn(game, ai))
                self.assertEqual(snapshot(game), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
