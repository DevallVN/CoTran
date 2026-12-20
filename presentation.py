"""Dữ liệu trình diễn bất biến: không đưa game thật cho các lớp vẽ."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BoardState:
    board: tuple[tuple[int, ...], ...]
    current_player: int
    winner: int | None
    is_draw: bool


@dataclass(frozen=True)
class RenderState:
    game: BoardState
    active_level: str
    next_level: str
    thinking: bool
    thinking_seconds: float
    ai_error: str | None
    last_move: tuple[int, int] | None
    winning_cells: tuple[tuple[int, int], ...]
    last_ai_ms: float | None

    @classmethod
    def capture(cls, controller):
        if isinstance(controller, cls):
            return controller
        game = controller.game
        board = BoardState(tuple(tuple(row) for row in game.board), game.current_player,
                           game.winner, game.is_draw)
        return cls(board, controller.active_level, controller.next_level, controller.thinking,
                   controller.thinking_seconds, controller.ai_error, controller.last_move,
                   tuple(controller.winning_cells), controller.last_ai_ms)


@dataclass(frozen=True)
class SpriteItem:
    image: object
    foot: tuple[float, float]
    anchor: tuple[float, float] = (0.5, 1.0)
    stable_id: int = 0

    @property
    def top_left(self):
        width, height = self.image.get_size()
        return (round(self.foot[0] - width * self.anchor[0]),
                round(self.foot[1] - height * self.anchor[1]))


def sort_by_feet(items):
    return sorted(items, key=lambda item: (item.foot[1], item.foot[0], item.stable_id))
