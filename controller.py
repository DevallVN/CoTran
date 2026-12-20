"""Điều phối trận đấu; không phụ thuộc Pygame, không sửa luật hoặc AI."""

from copy import deepcopy
from dataclasses import dataclass, field
import logging

from ai_worker import AIRequest, AIWorker
from game import CaroGame
from settings import DEFAULT_LEVEL, LEVEL_NAMES


@dataclass(frozen=True)
class GameEvent:
    name: str
    generation: int
    data: dict = field(default_factory=dict)


def find_winning_cells(game, last_move):
    """Chỉ tìm các ô để tô sáng SAU KHI core đã công nhận winner."""
    if game.winner is None or last_move is None:
        return ()
    row, col = last_move
    if game.board[row][col] != game.winner:
        return ()
    cells = set()
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        line = [(row, col)]
        for sign in (-1, 1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < game.size and 0 <= c < game.size and game.board[r][c] == game.winner:
                line.append((r, c))
                r += sign * dr
                c += sign * dc
        if len(line) >= 5:
            cells.update(line)
    return tuple(sorted(cells))


class GameController:
    def __init__(self, worker=None, level=DEFAULT_LEVEL):
        if level not in LEVEL_NAMES:
            raise ValueError("Độ khó không hợp lệ")
        self.worker = worker if worker is not None else AIWorker()
        self.game = CaroGame()
        self.active_level = self.next_level = level
        self.generation = 1
        self._request_id = 0
        self.pending = None
        self.closed = False
        self.ai_error = None
        self.last_move = None
        self.winning_cells = ()
        self.last_ai_ms = None
        self.last_ai_stats = None
        self.thinking_seconds = 0.0
        self._events = []
        self._emit("game_started", level=level)

    @property
    def thinking(self):
        return self.pending is not None

    @property
    def finished(self):
        return self.game.winner is not None or self.game.is_draw

    def _emit(self, name, **data):
        self._events.append(GameEvent(name, self.generation, data))

    def drain_events(self):
        events, self._events = self._events, []
        return events

    def select_level(self, level):
        if level not in LEVEL_NAMES:
            raise ValueError("Độ khó không hợp lệ")
        self.next_level = level

    def new_game(self):
        if self.closed:
            return False
        self.generation += 1
        self.worker.cancel_pending()
        self.pending = None
        self.game.reset()
        self.active_level = self.next_level
        self.ai_error = self.last_move = self.last_ai_ms = self.last_ai_stats = None
        self.winning_cells = ()
        self.thinking_seconds = 0.0
        self._emit("game_reset")
        self._emit("game_started", level=self.active_level)
        return True

    def can_human_move(self, row, col):
        return (not self.closed and not self.thinking and self.ai_error is None
                and self.game.is_valid_move(row, col, 1))

    def human_move(self, row, col):
        if not self.can_human_move(row, col):
            return False
        if not self.game.place_piece(row, col, 1):
            return False
        self._record_move(row, col, 1)
        if not self.finished:
            self._request_ai()
        return True

    def _record_move(self, row, col, player):
        self.last_move = (row, col)
        self._emit("piece_placed", row=row, col=col, player=player)
        if self.game.winner is not None:
            self.winning_cells = find_winning_cells(self.game, self.last_move)
            self._emit("game_won", winner=self.game.winner, cells=self.winning_cells)
        elif self.game.is_draw:
            self._emit("game_drawn")
        else:
            self._emit("turn_changed", player=self.game.current_player)

    def _request_ai(self):
        if self.closed or self.thinking or self.finished or self.game.current_player != 2:
            return False
        self._request_id += 1
        request = AIRequest(self.generation, self._request_id, self.active_level, deepcopy(self.game))
        self.pending = request
        self.thinking_seconds = 0.0
        self._emit("ai_thinking", active=True)
        try:
            self.worker.submit(request)
        except Exception as exc:
            self._ai_failed(str(exc))
            return False
        return True

    def _ai_failed(self, detail):
        was_thinking = self.thinking
        self.pending = None
        self.ai_error = "Máy chưa thể đi. Hãy thử lại hoặc chơi lại."
        if was_thinking:
            self._emit("ai_thinking", active=False)
        logging.getLogger(__name__).warning("AI error: %s", detail)

    def retry_ai(self):
        if self.ai_error is None or self.closed:
            return False
        self.ai_error = None
        return self._request_ai()

    def update(self, delta_time):
        if self.closed:
            return
        if self.thinking:
            self.thinking_seconds += max(0.0, delta_time)
        for result in self.worker.poll():
            pending = self.pending
            if pending is None or (result.generation, result.request_id) != (self.generation, pending.request_id):
                continue
            # Tiêu thụ token TRƯỚC khi áp dụng, không nhận cùng kết quả hai lần.
            self.pending = None
            self._emit("ai_thinking", active=False)
            if self.finished or self.game.current_player != 2:
                continue
            if result.error is not None:
                self._ai_failed(result.error)
                continue
            move = result.move
            if (not isinstance(move, tuple) or len(move) != 2
                    or not self.game.place_piece(move[0], move[1], 2)):
                self._ai_failed("AI trả None hoặc nước không hợp lệ")
                continue
            self.last_ai_ms = result.duration_ms
            self.last_ai_stats = result.stats
            self._record_move(move[0], move[1], 2)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.generation += 1
        self.pending = None
        self.worker.cancel_pending()
        self.worker.close()
