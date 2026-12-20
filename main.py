"""Tich hop luot may va chay kiem thu CORE-01/AI-01/AI-02/AI-03, chua co giao dien.

Nguoi choi dat quan bang game.place_piece(row, col, 1).
Sau nuoc di cua nguoi, goi play_ai_turn(game, ai) de may di neu hop le.
"""

from pathlib import Path
import unittest

from ai import AI_PLAYER, BaseAI
from game import CaroGame


def play_ai_turn(game: CaroGame, ai: BaseAI) -> bool:
    """Thuc hien luot may qua API game; False neu khong dat duoc quan."""
    move = ai.choose_move(game)
    if move is None:
        return False
    row, col = move
    return game.place_piece(row, col, AI_PLAYER)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
