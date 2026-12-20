"""Doi chung AI-02/AI-03, khong toi uu trong so theo ket qua.

Chay: python benchmark_ai.py --games 100 --seed 20261209 --output benchmark_ai02.json
AI-03: python benchmark_ai.py --suite ai03 --games 20 --seed 20261209
Hai AI van chon cho phe 2. Khi dieu khien phe 1, dung ban sao doi nhan 1/2.
Chi do choose_move(), gom ban sao noi bo cua HeuristicAI; khong do adapter,
kiem tra tinh hop le, place_piece(), hay ghi file. Khong warm-up/chon loc van.
"""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import json
from math import ceil
import os
from pathlib import Path
import platform
from time import perf_counter

from ai import DEFENSE_FACTOR, PATTERN_SCORES, WIN_SCORE, MinimaxAI, SearchConfig, create_ai
from game import CaroGame


def view_for_player(game, player):
    """Ban sao doc lap, doi nhan neu can de AI luon nhin minh la phe 2."""
    view = deepcopy(game)
    if player == 1:
        view.board = [[3 - cell if cell else 0 for cell in row] for row in game.board]
        view.current_player = 3 - game.current_player
        view.winner = 3 - game.winner if game.winner is not None else None
    return view


def state(game):
    return (game.size, tuple(tuple(row) for row in game.board), game.current_player, game.winner, game.is_draw)


# Muoi the mo dau cong bo truoc khi do. Moi the duoc choi hai lan, dao phe.
# Quan mo dau la bat buoc cho ca hai thuat toan, khong tinh vao thoi gian AI.
AI03_OPENINGS = (
    (),
    ((7, 7), (7, 8)),
    ((7, 7), (6, 6)),
    ((6, 7), (7, 6)),
    ((7, 7), (7, 8), (8, 7), (6, 7)),
    ((7, 7), (6, 6), (8, 8), (7, 6)),
    ((6, 6), (8, 8), (6, 8), (8, 6)),
    ((7, 7), (7, 9), (9, 7), (9, 9)),
    ((0, 0), (0, 1)),
    ((14, 14), (13, 13)),
)


def run_benchmark(games=100, seed=20261209, *, first_ai="heuristic", second_ai="random",
                  search_config=None, openings=None, progress=None):
    if type(games) is not int or games <= 0 or games % 2:
        raise ValueError("So van phai la so nguyen duong chan de chia deu quyen di truoc.")

    levels = {"heuristic": "normal", "random": "easy", "minimax": "hard"}
    if first_ai not in levels or second_ai not in levels or first_ai == second_ai:
        raise ValueError("Can hai thuat toan khac nhau: minimax, heuristic hoac random.")
    names = (first_ai, second_ai)
    settings = search_config if search_config is not None else SearchConfig()
    openings = ((),) if openings is None else tuple(openings)
    if not openings:
        raise ValueError("Danh sach the mo dau khong duoc rong.")
    summary = {
        name: {"wins": 0, "losses": 0, "draws": 0, "moves": 0,
               "total_seconds": 0.0, "max_ms": 0.0}
        for name in names
    }
    by_first = {
        name: {"games": 0, **{side + "_wins": 0 for side in names}, "draws": 0}
        for name in names
    }
    records = []
    move_metrics = []
    illegal_moves = 0

    for index in range(games):
        # Moi cap 2 van dung cung seed cua Random, dao quyen di truoc.
        random_seed = seed + index // 2
        first = names[index % 2]
        second = names[1 - index % 2]
        algorithms = {1: first, 2: second}
        agents = {}
        for name in names:
            if name == "random":
                agents[name] = create_ai("easy", seed=random_seed)
            elif name == "minimax":
                agents[name] = create_ai("hard", search_config=settings)
            else:
                agents[name] = create_ai("normal")
        game = CaroGame()
        history = []
        opening_id = (index // 2) % len(openings)
        opening = openings[opening_id]
        for row, col in opening:
            player = game.current_player
            if not game.place_piece(row, col, player) or game.winner is not None or game.is_draw:
                raise ValueError("The mo dau bat hop le hoac da ket thuc.")
            history.append([player, row, col])

        while game.winner is None and not game.is_draw:
            if len(history) >= game.size * game.size:
                raise RuntimeError("Van co vuot so o tren ban.")
            player = game.current_player
            name = algorithms[player]
            view = view_for_player(game, player)
            original_state, view_state = state(game), state(view)

            start = perf_counter()
            move = agents[name].choose_move(view)
            elapsed = perf_counter() - start

            if state(view) != view_state or state(game) != original_state:
                raise RuntimeError("AI thay doi trang thai khi chon nuoc: " + name)
            if (not isinstance(move, tuple) or len(move) != 2
                    or not game.is_valid_move(move[0], move[1], player)):
                illegal_moves += 1
                raise RuntimeError(f"Nuoc bat hop le o van {index + 1}: {name}, {move!r}")
            if not game.place_piece(*move, player):
                illegal_moves += 1
                raise RuntimeError("place_piece tu choi nuoc da duoc kiem tra.")

            stats = summary[name]
            stats["moves"] += 1
            stats["total_seconds"] += elapsed
            stats["max_ms"] = max(stats["max_ms"], elapsed * 1000)
            history.append([player, move[0], move[1]])
            metric = {"game": index + 1, "ply": len(history), "algorithm": name, "duration_ms": elapsed * 1000}
            if isinstance(agents[name], MinimaxAI):
                metric["search"] = asdict(agents[name].last_stats)
            move_metrics.append(metric)

        winner = algorithms[game.winner] if game.winner is not None else None
        by_first[first]["games"] += 1
        if winner is None:
            for name in names:
                summary[name]["draws"] += 1
            by_first[first]["draws"] += 1
        else:
            loser = next(name for name in names if name != winner)
            summary[winner]["wins"] += 1
            summary[loser]["losses"] += 1
            by_first[first][winner + "_wins"] += 1
        records.append({
            "game": index + 1,
            "random_seed": random_seed,
            "first": first,
            "winner": winner,
            "draw": game.is_draw,
            "opening_id": opening_id,
            "opening_plies": len(opening),
            "moves": history,
        })
        if progress is not None:
            progress(index + 1, games, records[-1])

    search_summary = {}
    for name, stats in summary.items():
        stats["win_rate_percent"] = stats["wins"] / games * 100
        stats["average_ms"] = stats["total_seconds"] * 1000 / stats["moves"]
        durations = sorted(metric["duration_ms"] for metric in move_metrics if metric["algorithm"] == name)
        stats["p95_ms"] = durations[ceil(0.95 * len(durations)) - 1]
        searches = [metric["search"] for metric in move_metrics if metric["algorithm"] == name and "search" in metric]
        if searches:
            count = len(searches)
            search_summary[name] = {
                "moves": count,
                "average_nodes_visited": sum(item["nodes_visited"] for item in searches) / count,
                "average_nodes_evaluated": sum(item["nodes_evaluated"] for item in searches) / count,
                "average_cutoffs": sum(item["alpha_beta_cutoffs"] for item in searches) / count,
                "average_completed_depth": sum(item["completed_depth"] for item in searches) / count,
                "completed_depth_histogram": dict(sorted(Counter(str(item["completed_depth"]) for item in searches).items())),
                "average_candidate_count": sum(item["candidate_count"] for item in searches) / count,
                "timeout_count": sum(item["timeout_count"] for item in searches),
                "timeout_rate_percent": sum(item["timeout_count"] > 0 for item in searches) / count * 100,
                "stop_reasons": dict(Counter(item["stop_reason"] for item in searches)),
            }

    return {
        "config": {
            "games": games,
            "algorithms": names,
            "base_seed": seed,
            "pairing": "alternate first player; same Random seed within each pair",
            "board_size": 15,
            "win_rule": "5 or more consecutive; blocked ends do not prevent winning",
            "weights": {f"{length},{ends}": value for (length, ends), value in PATTERN_SCORES.items()},
            "win_score": WIN_SCORE,
            "defense_factor": DEFENSE_FACTOR,
            "search_config": asdict(settings) if "minimax" in names else None,
            "openings": openings,
            "opening_policy": "same fixed prefix in each paired game; excluded from AI timing/move counts",
            "p95_method": "nearest rank: sorted durations[ceil(0.95 * count) - 1]",
            "tie_break": "score, squared distance to center, row, column",
            "timing_scope": "choose_move only; includes internal copies; excludes color adapter, validation and placement",
            "clock": "time.perf_counter",
            "warmup_games": 0,
            "selection": "all scheduled games; no discards or weight tuning",
        },
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "logical_cpus": os.cpu_count(),
        },
        "summary": summary,
        "by_first_player": by_first,
        "illegal_moves": illegal_moves,
        "search_summary": search_summary,
        "games": records,
        "move_metrics": move_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("ai02", "ai03"), default="ai02")
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--candidate-limit", type=int, default=12)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--target-ms", type=float, default=500)
    parser.add_argument("--budget-ms", type=float, default=1000)
    args = parser.parse_args()
    output = args.output or Path("benchmark_" + args.suite + ".json")
    if args.suite == "ai02":
        report = run_benchmark(args.games if args.games is not None else 100, args.seed)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k not in ("games", "move_metrics")}, indent=2))
    else:
        settings = SearchConfig(max_depth=args.max_depth, candidate_limit=args.candidate_limit,
                                candidate_radius=args.radius, target_time_ms=args.target_ms,
                                time_budget_ms=args.budget_ms)
        report = {"suite": "AI-03", "matches": {}}
        for opponent in ("random", "heuristic"):
            def progress(done, total, record):
                print(f"minimax vs {opponent}: {done}/{total}; winner={record['winner']}; plies={len(record['moves'])}", flush=True)

            match = run_benchmark(args.games if args.games is not None else 20, args.seed,
                                  first_ai="minimax", second_ai=opponent, search_config=settings,
                                  openings=AI03_OPENINGS, progress=progress)
            report["matches"]["minimax_vs_" + opponent] = match
            # Luu moi dot hoan thanh; khong ghi de bao cao AI-02.
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({k: match[k] for k in ("summary", "search_summary", "illegal_moves")}, indent=2), flush=True)
    print("Saved: " + str(output.resolve()), flush=True)


if __name__ == "__main__":
    main()
