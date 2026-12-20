"""Kiem thu loi game bang thu vien chuan: python -m unittest -v."""

import unittest

from game import CaroGame


class CaroGameTests(unittest.TestCase):
    def setUp(self):
        self.game = CaroGame()

    def snapshot(self, game):
        return (
            [row[:] for row in game.board],
            game.current_player,
            game.winner,
            game.is_draw,
        )

    def assert_rejected_without_change(self, game, row, col, player):
        before = self.snapshot(game)
        self.assertIs(game.place_piece(row, col, player), False)
        self.assertEqual(self.snapshot(game), before)

    def assert_initial_state(self, game):
        self.assertEqual(game.size, 15)
        self.assertEqual(game.board, [[0] * 15 for _ in range(15)])
        self.assertEqual(game.current_player, 1)
        self.assertIsNone(game.winner)
        self.assertIs(game.is_draw, False)

    def play_line(self, game, positions, player=1):
        """Cac quan doi thu tach roi de khong tao chien thang phu."""
        filler_row = 0 if any(row == 14 for row, _ in positions) else 14
        for index, (row, col) in enumerate(positions):
            if player == 2:
                self.assertTrue(game.place_piece(filler_row, index * 2, 1))
            self.assertTrue(game.place_piece(row, col, player))
            if index < len(positions) - 1:
                self.assertIsNone(game.winner)
                if player == 1:
                    self.assertTrue(game.place_piece(filler_row, index * 2, 2))

    def full_board_pattern(self):
        # 113 quan phe 1, 112 quan phe 2; khong co 5 quan o ca 4 huong.
        return [
            [1 if (row + col // 2) % 2 == 0 else 2 for col in range(15)]
            for row in range(15)
        ]

    def play_until_last_cell(self, game, pattern, last):
        """Dung API dat quan de tao trang thai 224 o hop le."""
        self.assertEqual(pattern[last[0]][last[1]], 1)
        positions = {1: [], 2: []}
        for row in range(15):
            for col in range(15):
                if (row, col) != last:
                    positions[pattern[row][col]].append((row, col))
        self.assertEqual(len(positions[1]), 112)
        self.assertEqual(len(positions[2]), 112)
        for pos1, pos2 in zip(positions[1], positions[2]):
            self.assertTrue(game.place_piece(*pos1, 1))
            self.assertTrue(game.place_piece(*pos2, 2))
            self.assertIsNone(game.winner)
            self.assertFalse(game.is_draw)
        self.assertEqual(sum(cell == 0 for row in game.board for cell in row), 1)
        self.assertEqual(game.board[last[0]][last[1]], 0)
        self.assertEqual(game.current_player, 1)

    def test_initial_state(self):
        self.assert_initial_state(self.game)
        self.assertFalse(self.game.check_draw())

    def test_board_rows_and_game_instances_are_independent(self):
        other = CaroGame()
        self.assertTrue(self.game.place_piece(0, 0, 1))
        self.assertEqual(self.game.board[1][0], 0)
        self.assert_initial_state(other)

    def test_legal_moves_alternate_players(self):
        for row, col, player in [(7, 7, 1), (7, 8, 2), (6, 7, 1)]:
            self.assertTrue(self.game.place_piece(row, col, player))
            self.assertEqual(self.game.board[row][col], player)
            self.assertEqual(self.game.current_player, 3 - player)

    def test_all_four_corners_are_legal(self):
        for row, col in [(0, 0), (0, 14), (14, 0), (14, 14)]:
            with self.subTest(row=row, col=col):
                game = CaroGame()
                self.assertTrue(game.place_piece(row, col, 1))

    def test_out_of_bounds_rejected_on_otherwise_legal_turn(self):
        for row, col in [(-1, 0), (0, -1), (15, 0), (0, 15), (-15, 7), (7, 100)]:
            with self.subTest(row=row, col=col):
                self.assert_rejected_without_change(self.game, row, col, 1)

    def test_non_integer_coordinates_rejected(self):
        for value in [1.0, 1.5, "1", None, True, False, [], {}]:
            for row, col in [(value, 7), (7, value)]:
                with self.subTest(row=row, col=col):
                    game = CaroGame()
                    self.assert_rejected_without_change(game, row, col, 1)

    def test_invalid_players_rejected(self):
        for player in [0, 3, -1, "1", None, True, False, 1.0, 2.0, [], {}]:
            with self.subTest(player=player):
                game = CaroGame()
                # Phe 2.0 phai bi tu choi ngay ca khi dang den luot phe 2.
                if player == 2:
                    self.assertTrue(game.place_piece(0, 0, 1))
                self.assert_rejected_without_change(game, 7, 7, player)

    def test_wrong_turn_rejected_on_empty_cell(self):
        self.assert_rejected_without_change(self.game, 7, 7, 2)
        self.assertTrue(self.game.place_piece(7, 7, 1))
        self.assert_rejected_without_change(self.game, 7, 8, 1)

    def test_occupied_cell_rejected_on_correct_turn(self):
        self.assertTrue(self.game.place_piece(7, 7, 1))
        self.assert_rejected_without_change(self.game, 7, 7, 2)
        self.assertTrue(self.game.place_piece(7, 8, 2))

    def test_five_in_each_direction_for_both_players(self):
        for player in (1, 2):
            for dr, dc in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
                with self.subTest(player=player, direction=(dr, dc)):
                    game = CaroGame()
                    positions = [(5 + i * dr, 5 + i * dc) for i in range(5)]
                    self.play_line(game, positions, player)
                    self.assertEqual(game.winner, player)
                    self.assertFalse(game.is_draw)
                    self.assertFalse(game.check_draw())
                    self.assertEqual(game.current_player, player)

    def test_wins_at_board_edges(self):
        lines = [
            [(0, i) for i in range(5)],
            [(i, 14) for i in range(5)],
            [(i, i) for i in range(5)],
            [(i, 14 - i) for i in range(5)],
        ]
        for positions in lines:
            with self.subTest(positions=positions):
                game = CaroGame()
                self.play_line(game, positions)
                self.assertEqual(game.winner, 1)

    def test_four_pieces_do_not_win(self):
        self.play_line(self.game, [(7, col) for col in range(4)])
        self.assertIsNone(self.game.winner)
        self.assertFalse(self.game.check_win(7, 0))
        self.assertFalse(self.game.is_draw)

    def test_gap_or_opponent_breaks_a_line(self):
        for middle in (0, 2):
            with self.subTest(middle=middle):
                # Fixture truc tiep de co lap phep dem quan lien tiep.
                game = CaroGame()
                game.board[7][2:8] = [1, 1, middle, 1, 1, 1]
                for col in (2, 3, 5, 6, 7):
                    self.assertFalse(game.check_win(7, col))

    def test_last_piece_counts_both_sides_in_every_direction(self):
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            for length in (5, 6, 7):
                with self.subTest(direction=(dr, dc), length=length):
                    game = CaroGame()
                    offsets = [offset for offset in range(-2, length - 2) if offset != 0]
                    positions = [(7 + offset * dr, 7 + offset * dc) for offset in offsets]
                    self.play_line(game, positions + [(7, 7)])
                    self.assertEqual(game.winner, 1)

    def test_five_blocked_at_both_ends_still_wins(self):
        for col in range(3, 7):
            self.assertTrue(self.game.place_piece(7, col, 1))
            blocker = {3: (7, 2), 4: (7, 8), 5: (0, 0), 6: (0, 2)}[col]
            self.assertTrue(self.game.place_piece(*blocker, 2))
        self.assertTrue(self.game.place_piece(7, 7, 1))
        self.assertEqual(self.game.winner, 1)

    def test_check_win_empty_cell_is_false(self):
        self.assertFalse(self.game.check_win(7, 7))

    def test_check_win_invalid_coordinates_is_false(self):
        # Dat 5 quan sat mep de phat hien loi chi so am quay vong.
        self.play_line(self.game, [(14, col) for col in range(5)])
        before = self.snapshot(self.game)
        for row, col in [(-1, 0), (14, -15), (15, 0), (0, 15), (1.0, 0), ("0", 0), (None, 0), (True, 0)]:
            with self.subTest(row=row, col=col):
                self.assertIs(self.game.check_win(row, col), False)
                self.assertEqual(self.snapshot(self.game), before)

    def test_check_win_boolean_coordinates_rejected(self):
        # Cac o ma bool co the tro toi deu thuoc chuoi thang, khong phai o trong.
        self.game.board[0][:5] = [1] * 5
        self.game.board[1][:5] = [2] * 5
        for row, col in [(True, 0), (False, 0), (0, True), (0, False)]:
            with self.subTest(row=row, col=col):
                self.assertIs(self.game.check_win(row, col), False)

    def test_check_win_does_not_join_opposite_edges(self):
        self.game.board[7][0:2] = [1, 1]
        self.game.board[7][12:15] = [1, 1, 1]
        self.assertFalse(self.game.check_win(7, 0))
        self.assertFalse(self.game.check_win(7, 14))

    def test_move_after_win_rejected_on_empty_cell_and_correct_turn(self):
        self.play_line(self.game, [(7, col) for col in range(5)])
        self.assertEqual(self.game.board[0][0], 0)
        self.assert_rejected_without_change(self.game, 0, 0, self.game.current_player)

    def test_full_board_draw_through_legal_moves(self):
        last = (14, 13)
        self.play_until_last_cell(self.game, self.full_board_pattern(), last)
        self.assertFalse(self.game.check_draw())
        self.assertTrue(self.game.place_piece(*last, 1))
        self.assertTrue(self.game.is_draw)
        self.assertTrue(self.game.check_draw())
        self.assertIsNone(self.game.winner)
        self.assertEqual(self.game.current_player, 1)
        self.assertFalse(any(0 in row for row in self.game.board))
        self.assert_rejected_without_change(self.game, 0, 0, self.game.current_player)
        for row in range(15):
            for col in range(15):
                self.assertFalse(self.game.check_win(row, col))

    def test_draw_guard_rejects_otherwise_legal_move(self):
        # Ban hoa that da day: moi nuoc deu cung vi pham dieu kien o trong.
        # Fixture co lap is_draw de chung minh chinh co ket thuc chan nuoc di.
        self.game.is_draw = True
        self.assertEqual(self.game.board[7][7], 0)
        self.assert_rejected_without_change(self.game, 7, 7, 1)

    def test_last_cell_win_takes_priority_over_draw(self):
        pattern = self.full_board_pattern()
        pattern[0][2] = pattern[0][3] = 1
        pattern[14][0] = pattern[14][1] = 2
        last = (0, 4)
        self.play_until_last_cell(self.game, pattern, last)
        self.assertFalse(self.game.check_draw())
        self.assertTrue(self.game.place_piece(*last, 1))
        self.assertFalse(any(0 in row for row in self.game.board))
        self.assertEqual(self.game.winner, 1)
        self.assertFalse(self.game.is_draw)
        self.assertFalse(self.game.check_draw())

    def test_reset_in_progress(self):
        self.assertTrue(self.game.place_piece(7, 7, 1))
        self.game.reset()
        self.assert_initial_state(self.game)
        self.assertTrue(self.game.place_piece(7, 7, 1))
        self.assertEqual(self.game.current_player, 2)

    def test_reset_after_either_player_wins(self):
        for player in (1, 2):
            with self.subTest(player=player):
                game = CaroGame()
                self.play_line(game, [(7, col) for col in range(5)], player)
                self.assertEqual(game.winner, player)
                game.reset()
                self.assert_initial_state(game)
                self.assertTrue(game.place_piece(7, 7, 1))

    def test_reset_after_draw(self):
        last = (14, 13)
        self.play_until_last_cell(self.game, self.full_board_pattern(), last)
        self.assertTrue(self.game.place_piece(*last, 1))
        self.assertTrue(self.game.is_draw)
        self.game.reset()
        self.assert_initial_state(self.game)
        self.assertTrue(self.game.place_piece(*last, 1))

    def test_repeated_reset_keeps_rows_independent(self):
        for _ in range(3):
            self.game.reset()
            self.assert_initial_state(self.game)
            self.assertTrue(self.game.place_piece(0, 0, 1))
            self.assertEqual(self.game.board[1][0], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
