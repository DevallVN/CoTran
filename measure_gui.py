"""Đo GUI tự động với worker Hard thật; không phải kiểm thử bằng mắt.

Mặc định mở cửa sổ Windows rồi tự đóng. --headless dùng SDL dummy.
10 ca stress lấy từ 10 nước Minimax lâu nhất trong benchmark AI-03 đã lưu.
Độ trễ input là MOUSEMOTION tổng hợp trong SDL, không phải chuột phần cứng.
"""

import argparse
from copy import deepcopy
import json
from math import ceil
import os
from pathlib import Path
import platform
from statistics import mean
import threading
from time import perf_counter


def distribution(values):
    if not values:
        return {"count": 0, "average": None, "p95": None, "maximum": None}
    ordered = sorted(values)
    return {"count": len(values), "average": mean(values),
            "p95": ordered[ceil(0.95 * len(values)) - 1], "maximum": ordered[-1]}


def stress_cases(root):
    from benchmark_ai import view_for_player
    from game import CaroGame

    report = json.loads((root / "benchmark_ai03.json").read_text(encoding="utf-8"))
    match = report["matches"]["minimax_vs_heuristic"]
    metrics = sorted((m for m in match["move_metrics"] if m["algorithm"] == "minimax"),
                     key=lambda m: (-m["duration_ms"], m["game"], m["ply"]))[:10]
    cases = []
    for metric in metrics:
        record = match["games"][metric["game"] - 1]
        game = CaroGame()
        history = record["moves"][:metric["ply"] - 1]
        for player, row, col in history:
            if not game.place_piece(row, col, player):
                raise RuntimeError("Lịch sử benchmark không hợp lệ")
        view = view_for_player(game, game.current_player)
        _, row, col = history[-1]
        if view.board[row][col] != 1:
            raise RuntimeError("Không xác định được nước người chơi trước lượt máy")
        view.board[row][col] = 0
        view.current_player = 1
        cases.append((metric, view, (row, col)))
    return cases


def measure(headless=False):
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    from app import GameApplication
    from controller import GameController
    from settings import DISPLAY

    root = Path(__file__).resolve().parent
    cases = stress_cases(root)
    pygame.display.init()
    surface = pygame.display.set_mode((DISPLAY.width, DISPLAY.height))
    pygame.display.set_caption("CoTran — Kiểm tra tự động GUI-01 · sẽ tự đóng")
    controller = GameController(level="hard")
    app = GameApplication(surface, controller)
    clock = pygame.time.Clock()
    stopped = threading.Event()
    frames, active_frames, render_times, input_lags, active_input_lags = [], [], [], [], []
    active_results = []
    received = []
    original_poll = controller.worker.poll

    def poll():
        results = original_poll()
        received.extend((r.generation, r.request_id) for r in results)
        return results

    controller.worker.poll = poll

    def send_probes():
        while not stopped.wait(0.01):
            try:
                pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=DISPLAY.cell_center(5, 5),
                                                    rel=(0, 0), buttons=(0, 0, 0), probe_sent=perf_counter()))
            except pygame.error:
                break

    probe = threading.Thread(target=send_probes, daemon=True)
    probe.start()
    last_end = perf_counter()
    report = {"mode": "headless" if headless else "windowed", "status": "running",
              "measurement": "SDL loop FPS and synthetic mouse-motion dispatch; not physical input-to-photon latency",
              "stress_policy": "10 highest recorded Hard move durations from existing AI-03 minimax_vs_heuristic, without changing AI settings",
              "target_fps": DISPLAY.target_fps, "window_size": [DISPLAY.width, DISPLAY.height],
              "environment": {"python": platform.python_version(), "pygame": pygame.version.ver,
                              "sdl": pygame.get_sdl_version(), "video_driver": pygame.display.get_driver(),
                              "platform": platform.platform(), "logical_cpus": os.cpu_count()},
              "cases": active_results}

    def pump():
        nonlocal last_end
        delta = clock.tick(DISPLAY.target_fps) / 1000
        thinking = controller.thinking
        events = pygame.event.get()
        app.handle_events(events)
        dispatched = perf_counter()
        if not app.running:
            raise RuntimeError("Cửa sổ đo đã bị đóng trước khi hoàn thành")
        for event in events:
            if hasattr(event, "probe_sent"):
                lag = (dispatched - event.probe_sent) * 1000
                input_lags.append(lag)
                if thinking:
                    active_input_lags.append(lag)
        app.update(delta)
        app.fps = clock.get_fps()
        start_render = perf_counter()
        app.render()
        pygame.display.flip()
        end = perf_counter()
        frame_ms = (end - last_end) * 1000
        last_end = end
        frames.append(frame_ms)
        render_times.append((end - start_render) * 1000)
        if thinking:
            active_frames.append(frame_ms)

    def prepare(case):
        metric, game, human_move = case
        controller.select_level("hard")
        controller.new_game()
        controller.game = deepcopy(game)  # Fixture chỉ trong bộ đo, không có trong game loop.
        if not controller.human_move(*human_move):
            raise RuntimeError("Không khởi chạy được ca stress")
        return metric

    try:
        for _ in range(120):
            pump()
        for case in cases:
            metric = prepare(case)
            # Click liên tục khi pending: chỉ di chuyển chuột, không được thêm quân.
            before = deepcopy(controller.game.board)
            clicks = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=DISPLAY.cell_center(0, 0)) for _ in range(20)]
            app.handle_events(clicks)
            if controller.game.board != before:
                raise RuntimeError("Click trong lượt AI làm thay đổi bàn cờ")
            start = perf_counter()
            deadline = start + 10
            while controller.thinking and perf_counter() < deadline:
                pump()
            if controller.thinking or controller.ai_error is not None:
                raise RuntimeError("Worker stress không hoàn thành hợp lệ")
            active_results.append({"source_game": metric["game"], "source_ply": metric["ply"],
                                   "response_ms": (perf_counter() - start) * 1000,
                                   "worker_ms": controller.last_ai_ms, "search": controller.last_ai_stats})
            if len(active_results) == 1:
                app.render()
                pygame.image.save(surface, root / "gui_preview.png")

        prepare(cases[0])
        pump()
        if not controller.thinking:
            raise RuntimeError("Ca Reset cần Hard đang chạy")
        old_token = (controller.generation, controller.pending.request_id)
        controller.select_level("easy")
        button = next(b for b in app.renderer.ui.buttons if b.action == "new_game")
        start = perf_counter()
        app.handle_events([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pygame.Rect(button.bounds).center)])
        report["reset_handler_ms_while_hard_pending"] = (perf_counter() - start) * 1000
        if any(any(row) for row in controller.game.board):
            raise RuntimeError("Reset chưa xóa bàn cờ")
        controller.human_move(0, 0)
        new_token = (controller.generation, controller.pending.request_id)
        observed_old = False
        deadline = perf_counter() + 10
        while controller.thinking and perf_counter() < deadline:
            pump()
            if old_token in received and new_token not in received:
                if sum(cell != 0 for row in controller.game.board for cell in row) != 1:
                    raise RuntimeError("Kết quả cũ đã lọt vào ván mới")
                observed_old = True
        report["late_hard_result_discarded"] = observed_old and new_token in received
        if not report["late_hard_result_discarded"] or controller.ai_error:
            raise RuntimeError("Kiểm tra kết quả muộn thất bại")

        prepare(cases[0])
        pump()
        report["close_test_started_while_thinking"] = controller.thinking
        stopped.set()
        probe.join(timeout=0.5)
        start = perf_counter()
        app.handle_events([pygame.event.Event(pygame.QUIT)])
        report["close_handler_ms_while_hard_pending"] = (perf_counter() - start) * 1000
        report["worker_alive_after_close"] = controller.worker.alive
        if not report["close_test_started_while_thinking"] or report["worker_alive_after_close"]:
            raise RuntimeError("Worker chưa dừng đúng khi thoát")
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stopped.set()
        probe.join(timeout=0.5)
        app.close()
        pygame.quit()
    report["frame_ms"] = distribution(frames)
    report["frame_ms_while_hard_pending"] = distribution(active_frames)
    report["render_and_flip_ms"] = distribution(render_times)
    report["synthetic_mouse_event_latency_ms"] = distribution(input_lags)
    report["synthetic_mouse_event_latency_ms_while_hard_pending"] = distribution(active_input_lags)
    report["average_loop_fps"] = 1000 / mean(frames) if frames else None
    report["average_loop_fps_while_hard_pending"] = 1000 / mean(active_frames) if active_frames else None
    report["manual_visual_testing"] = "not performed by a human"
    return report


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "gui_metrics.json")
    args = parser.parse_args()
    result = measure(args.headless)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2, ensure_ascii=True))
    raise SystemExit(0 if result["status"] == "PASS" else 1)
