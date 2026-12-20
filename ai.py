"""AI chi chon toa do cho phe 2; CaroGame quan ly toan bo luat choi."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
import random
from time import perf_counter

from game import CaroGame


AI_PLAYER = 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
WIN_SCORE = 1_000_000
DEFENSE_FACTOR = 1.2
# Khoa la (do dai chuoi, so dau trong). Cac mau con lai duoc 0 diem.
PATTERN_SCORES = {
    (4, 2): 100_000,
    (4, 1): 10_000,
    (3, 2): 1_000,
    (3, 1): 100,
    (2, 2): 50,
    (2, 1): 10,
    (1, 2): 1,
}


class BaseAI(ABC):
    """Giao dien chung cho Random, Heuristic va Minimax sau nay."""

    @abstractmethod
    def choose_move(self, game: CaroGame) -> tuple[int, int] | None:
        """Tra ve (row, col) hoac None; khong thay doi trang thai game."""
        raise NotImplementedError


class RandomAI(BaseAI):
    """Easy: chon deu ngau nhien trong toan bo nuoc di hop le.

    Dung seed HOAC rng. RNG duoc giu lai va tien trang thai sau moi lan
    chon; khong tao lai tu seed trong choose_move(). Khong dung RNG toan cuc.
    """

    def __init__(self, *, seed=None, rng: random.Random | None = None):
        if seed is not None and rng is not None:
            raise ValueError("Chi truyen seed hoac rng, khong truyen ca hai.")
        self._rng = rng if rng is not None else random.Random(seed)

    def choose_move(self, game: CaroGame) -> tuple[int, int] | None:
        moves = game.get_legal_moves(AI_PLAYER)
        if not moves:
            return None
        return self._rng.choice(moves)


class HeuristicAI(BaseAI):
    """Normal: thang ngay, chan thang ngay, sau do cham diem chien thuat.

    Moi phep thu quan deu dien ra tren mot ban sao doc lap. Khong tim kiem
    nhieu luot. Dong diem: gan tam hon, sau do hang nho hon, cot nho hon.
    """

    def choose_move(self, game: CaroGame) -> tuple[int, int] | None:
        moves = game.get_legal_moves(AI_PLAYER)
        if not moves:
            return None

        simulation = deepcopy(game)
        winning_moves = self._winning_moves(simulation, moves, AI_PLAYER)
        if winning_moves:
            return self._best_move(simulation, winning_moves)

        threats = self._winning_moves(simulation, moves, 3 - AI_PLAYER)
        # Nhieu o thang khac nhau: chan mot o van de lai moi de doa khac.
        # Day chi la lua chon giam thiet hai, khong bao dam phong thu thanh cong.
        candidates = threats if threats else moves
        return self._best_move(simulation, candidates)

    def _winning_moves(self, simulation, moves, player):
        """Quet TOAN BO ung vien; luat thang do CaroGame quyet dinh."""
        result = []
        for row, col in moves:
            simulation.board[row][col] = player
            try:
                if simulation.check_win(row, col):
                    result.append((row, col))
            finally:
                simulation.board[row][col] = 0
        return result

    def _best_move(self, simulation, moves):
        center = (simulation.size - 1) / 2

        def priority(move):
            row, col = move
            distance = (row - center) ** 2 + (col - center) ** 2
            return (self._score_move(simulation, row, col), -distance, -row, -col)

        return max(moves, key=priority)

    def _score_move(self, simulation, row, col):
        attack = self._score_for_player(simulation, row, col, AI_PLAYER)
        defense = self._score_for_player(simulation, row, col, 3 - AI_PLAYER)
        return attack + DEFENSE_FACTOR * defense

    def _score_for_player(self, simulation, row, col, player):
        """Thu dat quan tai o trong, cong diem 4 huong, roi don sach ban sao."""
        simulation.board[row][col] = player
        try:
            return sum(
                self._score_line(simulation, row, col, dr, dc)
                for dr, dc in DIRECTIONS
            )
        finally:
            simulation.board[row][col] = 0

    def _score_line(self, simulation, row, col, dr, dc):
        """Dem chuoi qua quan vua thu; bien va quan doi phuong deu chan dau."""
        player = simulation.board[row][col]
        length = 1
        open_ends = 0
        for step in (1, -1):
            r, c = row + step * dr, col + step * dc
            while 0 <= r < simulation.size and 0 <= c < simulation.size:
                cell = simulation.board[r][c]
                if cell != player:
                    if cell == 0:
                        open_ends += 1
                    break
                length += 1
                r += step * dr
                c += step * dc

        # 5+ van thang khi bi chan hai dau, dung luat CORE-01.
        if length >= 5:
            return WIN_SCORE
        return PATTERN_SCORES.get((length, open_ends), 0)


MATE_SCORE = 1_000_000_000_000


@dataclass(frozen=True)
class SearchConfig:
    max_depth: int = 3
    candidate_limit: int = 12
    candidate_radius: int = 2
    target_time_ms: float | None = 500
    time_budget_ms: float | None = 1000
    use_alpha_beta: bool = True

    def __post_init__(self):
        for name in ("max_depth", "candidate_limit", "candidate_radius"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(name + " phai la so nguyen duong.")
        for name in ("target_time_ms", "time_budget_ms"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in (int, float) or not isfinite(value) or value < 0
            ):
                raise ValueError(name + " phai la so huu han khong am hoac None.")
        if type(self.use_alpha_beta) is not bool:
            raise ValueError("use_alpha_beta phai la bool.")


@dataclass
class SearchStats:
    nodes_visited: int = 0
    nodes_evaluated: int = 0
    alpha_beta_cutoffs: int = 0
    completed_depth: int = 0
    duration_ms: float = 0.0
    timeout_count: int = 0
    candidate_count: int = 0  # So ung vien o goc, sau bao ve nuoc chien thuat.
    candidates_generated: int = 0  # Tong ung vien sinh ra, gom cac tang lap lai.
    decision_value: float | None = None
    stop_reason: str = "no_legal_moves"


class SearchTimeout(Exception):
    """Tin hieu noi bo de thao tac finally khoi phuc tat ca nhanh dang mo."""


class MinimaxAI(BaseAI):
    """Hard: MAX/MIN, Alpha-Beta, iterative deepening va ngan sach mem.

    player mac dinh la 2; co the dung 1 de kiem thu/doi chung. Chi tao mot
    ban sao game, moi nhanh dung place_piece() va khoi phuc trong finally.
    Dong gia tri Minimax: giu nuoc dau tien trong thu tu sap xep co dinh.
    Mot doi tuong AI duoc su dung tuan tu, khong chia se giua cac luong.
    """

    def __init__(self, *, player=AI_PLAYER, config=None, clock=perf_counter):
        if type(player) is not int or player not in (1, 2):
            raise ValueError("player phai la 1 hoac 2.")
        if config is not None and not isinstance(config, SearchConfig):
            raise TypeError("config phai la SearchConfig.")
        self.player = player
        self.config = config if config is not None else SearchConfig()
        self.last_stats = SearchStats()
        self._clock = clock
        self._deadline = None
        self._heuristic = HeuristicAI()

    def choose_move(self, game: CaroGame) -> tuple[int, int] | None:
        self.last_stats = SearchStats()
        start = self._clock()
        budget = self.config.time_budget_ms
        self._deadline = None if budget is None else start + budget / 1000
        try:
            legal = game.get_legal_moves(self.player)
            if not legal:
                return None
            simulation = deepcopy(game)
            if all(cell == 0 for row in simulation.board for cell in row):
                self.last_stats.candidate_count = 1
                self.last_stats.stop_reason = "empty_board"
                center = simulation.size // 2
                return (center, center)

            # Luon hoan tat quet chien thuat o goc de nuoc du phong biet
            # thang/chan ngay. Vi vay day khong phai gioi han thoi gian cung.
            candidates = self._generate_candidates(simulation, check_time=False)
            self.last_stats.candidate_count = len(candidates)
            best_move = candidates[0]
            self.last_stats.stop_reason = "max_depth"

            for depth in range(1, self.config.max_depth + 1):
                try:
                    self._check_time()
                    value, move = self._search_root(simulation, candidates, depth)
                except SearchTimeout:
                    self.last_stats.timeout_count += 1
                    self.last_stats.stop_reason = "timeout"
                    break
                # Khong nhan nuoc tot nhat tu mot tang dang tim do dang.
                best_move = move
                self.last_stats.completed_depth = depth
                self.last_stats.decision_value = value
                if abs(value) >= MATE_SCORE - depth:
                    self.last_stats.stop_reason = "terminal_in_searched_tree"
                    break
                target = self.config.target_time_ms
                if target is not None and (self._clock() - start) * 1000 >= target:
                    self.last_stats.stop_reason = "target_time"
                    break
            return best_move
        finally:
            self.last_stats.duration_ms = (self._clock() - start) * 1000
            self._deadline = None

    def _check_time(self):
        if self._deadline is not None and self._clock() >= self._deadline:
            raise SearchTimeout

    @contextmanager
    def _play(self, simulation, move):
        row, col = move
        previous = (simulation.current_player, simulation.winner, simulation.is_draw)
        old_cell = simulation.board[row][col]
        try:
            if not simulation.place_piece(row, col, simulation.current_player):
                raise ValueError("Nhanh tim kiem co nuoc bat hop le.")
            yield
        finally:
            simulation.board[row][col] = old_cell
            simulation.current_player, simulation.winner, simulation.is_draw = previous

    def _immediate_wins(self, simulation, legal, player, check_time):
        wins = []
        for row, col in legal:
            if check_time:
                self._check_time()
            simulation.board[row][col] = player
            try:
                if simulation.check_win(row, col):
                    wins.append((row, col))
            finally:
                simulation.board[row][col] = 0
        return wins

    def _generate_candidates(self, simulation, *, check_time=True):
        if check_time:
            self._check_time()
        player = simulation.current_player
        legal = simulation.get_legal_moves(player)
        # Quet het ca hai phe TRUOC khi ap dung ban kinh hay gioi han.
        wins = self._immediate_wins(simulation, legal, player, check_time)
        blocks = self._immediate_wins(simulation, legal, 3 - player, check_time)
        if wins:
            candidates = wins  # Thang ngay ket thuc van, khong can chan.
        elif blocks:
            candidates = blocks  # Khong bo bat ky o chan nao vi candidate_limit.
        else:
            radius = self.config.candidate_radius
            nearby = set()
            for row in range(simulation.size):
                for col in range(simulation.size):
                    if simulation.board[row][col] == 0:
                        continue
                    for r in range(max(0, row - radius), min(simulation.size, row + radius + 1)):
                        for c in range(max(0, col - radius), min(simulation.size, col + radius + 1)):
                            nearby.add((r, c))
            candidates = [move for move in legal if move in nearby] or legal

        center = (simulation.size - 1) / 2

        def order(move):
            if check_time:
                self._check_time()
            row, col = move
            # Diem MOT NUOC chi de sap xep, khong dung lam diem la Minimax.
            attack = self._heuristic._score_for_player(simulation, row, col, player)
            defense = self._heuristic._score_for_player(simulation, row, col, 3 - player)
            score = attack + DEFENSE_FACTOR * defense
            distance = (row - center) ** 2 + (col - center) ** 2
            return (-score, distance, row, col)

        ordered = sorted(candidates, key=order)
        if not wins and not blocks:
            ordered = ordered[:self.config.candidate_limit]
        self.last_stats.candidates_generated += len(ordered)
        return ordered

    def _search_root(self, simulation, candidates, depth):
        self.last_stats.nodes_visited += 1
        best_value = float("-inf")
        best_move = candidates[0]
        alpha, beta = float("-inf"), float("inf")
        for move in candidates:
            self._check_time()
            with self._play(simulation, move):
                value = self._search(simulation, depth - 1, alpha, beta, ply=1)
            if value > best_value:
                best_value, best_move = value, move
            if self.config.use_alpha_beta:
                alpha = max(alpha, best_value)
        return best_value, best_move

    def _search(self, simulation, depth, alpha, beta, ply):
        self.last_stats.nodes_visited += 1
        self._check_time()
        if simulation.winner is not None:
            self.last_stats.nodes_evaluated += 1
            return MATE_SCORE - ply if simulation.winner == self.player else -MATE_SCORE + ply
        if simulation.is_draw or simulation.check_draw():
            self.last_stats.nodes_evaluated += 1
            return 0
        if depth == 0:
            self.last_stats.nodes_evaluated += 1
            return self.evaluate_board(simulation)

        candidates = self._generate_candidates(simulation)
        maximizing = simulation.current_player == self.player
        value = float("-inf") if maximizing else float("inf")
        for move in candidates:
            with self._play(simulation, move):
                child = self._search(simulation, depth - 1, alpha, beta, ply + 1)
            if maximizing:
                value = max(value, child)
                if self.config.use_alpha_beta:
                    alpha = max(alpha, value)
            else:
                value = min(value, child)
                if self.config.use_alpha_beta:
                    beta = min(beta, value)
            if self.config.use_alpha_beta and alpha >= beta:
                self.last_stats.alpha_beta_cutoffs += 1
                break
        return value

    def evaluate_board(self, game):
        """Cong moi chuoi toi da DUNG MOT LAN o moi huong, tu goc nhin player.

        Diem ban = tong chuoi phe AI - 1.2 * tong chuoi doi thu.
        Khong phu thuoc phe dang den luot; diem terminal lon hon moi diem la.
        """
        if game.winner is not None:
            return MATE_SCORE if game.winner == self.player else -MATE_SCORE
        if game.is_draw or game.check_draw():
            return 0
        totals = {1: 0, 2: 0}
        for row in range(game.size):
            for col in range(game.size):
                player = game.board[row][col]
                if player == 0:
                    continue
                for dr, dc in DIRECTIONS:
                    r, c = row - dr, col - dc
                    before_in_bounds = 0 <= r < game.size and 0 <= c < game.size
                    if before_in_bounds and game.board[r][c] == player:
                        continue  # Da tinh chuoi nay tu quan dau tien.
                    open_ends = int(before_in_bounds and game.board[r][c] == 0)
                    length = 0
                    r, c = row, col
                    while 0 <= r < game.size and 0 <= c < game.size and game.board[r][c] == player:
                        length += 1
                        r += dr
                        c += dc
                    if 0 <= r < game.size and 0 <= c < game.size and game.board[r][c] == 0:
                        open_ends += 1
                    totals[player] += WIN_SCORE if length >= 5 else PATTERN_SCORES.get((length, open_ends), 0)
        value = totals[self.player] - DEFENSE_FACTOR * totals[3 - self.player]
        return max(-MATE_SCORE / 2, min(MATE_SCORE / 2, value))


def create_ai(level: str = "easy", *, seed=None, rng: random.Random | None = None,
              search_config: SearchConfig | None = None, player: int = AI_PLAYER) -> BaseAI:
    """Easy: Random; Normal: Heuristic; Hard: Minimax voi Alpha-Beta.

    Seed/rng chi dung cho easy. Normal phan xu on dinh, khong dung ngau nhien.
    search_config/player chi dung cho hard; mac dinh may van la phe 2.
    """
    if level == "easy":
        return RandomAI(seed=seed, rng=rng)
    if level == "normal":
        return HeuristicAI()
    if level == "hard":
        return MinimaxAI(player=player, config=search_config)
    raise ValueError("Cap do AI khong hop le; dung easy, normal hoac hard.")
