"""Đo RENDER-01: vòng lặp Windows liên tục, resize, 225 sprite và Hard worker.

Mặc định 600 giây. Có thể giảm --seconds để chẩn đoán, nhưng không gọi đó là
kiểm thử 10 phút. Không sửa AI hoặc luật. Các bàn ít/nhiều/225 quân là view
bất biến phục vụ rendering; không giả vờ để AI đánh trên bàn đã đầy.
"""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def memory_bytes():
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak", "working", "qp", "q", "qnp", "qn", "page", "peakpage", "private")
        ]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb)
    return counters.working if ok else None


def measure(seconds, output, headless=False):
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    from app import GameApplication
    from asset_manager import AssetManager
    from controller import GameController
    from measure_gui import distribution, stress_cases
    from presentation import RenderState
    from renderer import BoardRenderer
    from settings import DISPLAY

    root = Path(__file__).resolve().parent
    pygame.display.init()
    screen = pygame.display.set_mode((1100, 790), pygame.RESIZABLE)
    pygame.display.set_caption("CoTran RENDER-01 — Đo tự động 10 phút · sẽ tự đóng")
    controller = GameController(level="hard")
    app = GameApplication(screen, controller, render_mode="sprites")
    base = RenderState.capture(controller)
    views = {}
    for count in (6, 150, 225):
        board = tuple(tuple((1 if (r + c // 2) % 2 == 0 else 2) if r * 15 + c < count else 0
                            for c in range(15)) for r in range(15))
        views[count] = replace(base, game=replace(base.game, board=board, is_draw=count == 225),
                               last_move=((count - 1) // 15, (count - 1) % 15))
    sizes = ((1100, 790), (880, 632), (1280, 720), (960, 540), (640, 480), (600, 780))
    frame_samples = defaultdict(list)
    draw_samples = defaultdict(list)
    resize_samples = []
    hard_frames = []
    hard_jobs = []
    reset_checks = []
    samples = []
    observed_results = []
    original_poll = controller.worker.poll

    def poll():
        results = original_poll()
        observed_results.extend((item.generation, item.request_id) for item in results)
        return results

    controller.worker.poll = poll
    report = {
        "status": "running", "requested_seconds": seconds, "target_fps": 60,
        "mode": "headless" if headless else "windowed", "scenario_sizes": sizes,
        "measurement": "render-loop intervals including event/update/render/flip/resize; not physical refresh or input-to-photon",
        "view_fixtures": [6, 150, 225], "ai_settings": "unchanged AI-03 defaults",
        "environment": {"python": platform.python_version(), "pygame": pygame.version.ver,
                        "sdl": pygame.get_sdl_version(), "video_driver": pygame.display.get_driver(),
                        "desktop_sizes": pygame.display.get_desktop_sizes(), "platform": platform.platform(),
                        "logical_cpus": os.cpu_count()},
        "hard_jobs": hard_jobs, "reset_checks": reset_checks, "resource_samples": samples,
        "manual_acceptance": "V0.1 owner accepted 27/27; RENDER-01 owner visual acceptance not yet performed",
    }
    try:
        import ctypes
        hwnd = pygame.display.get_wm_info().get("window")
        get_dpi = ctypes.windll.user32.GetDpiForWindow
        get_dpi.argtypes = [ctypes.c_void_p]
        report["environment"]["observed_window_dpi"] = get_dpi(ctypes.c_void_p(hwnd)) if hwnd else None
    except (AttributeError, OSError):
        report["environment"]["observed_window_dpi"] = None

    def render_view(view):
        app.renderer.draw(app.logical_surface, view, mouse=app.mouse, fps=app.fps)
        app.viewport.present(app.logical_surface, app.surface)
        pygame.display.flip()

    def resize(size):
        before = perf_counter()
        app.handle_events([pygame.event.Event(pygame.VIDEORESIZE, size=size, w=size[0], h=size[1])])
        resize_samples.append((perf_counter() - before) * 1000)
        for cell in ((0, 0), (7, 7), (14, 14)):
            logical = app.viewport.to_logical(app.viewport.to_window(DISPLAY.cell_center(*cell)))
            if DISPLAY.cell_at(logical) != cell:
                raise RuntimeError("Ánh xạ ô sai sau resize")

    start = None
    try:
        # Preflight/screenshot nằm trước thời gian soak, không trộn I/O ảnh vào frame.
        for count in (6, 225):
            render_view(views[count])
            pygame.image.save(app.surface, root / ("render_preview.png" if count == 6 else "render_225.png"))
        resize((600, 780))
        render_view(views[225])
        pygame.image.save(app.surface, root / "render_portrait.png")
        resize((1100, 790))
        missing = BoardRenderer(mode="sprites", assets=AssetManager(root / "assets" / "__missing_probe__"))
        missing.draw(app.logical_surface, views[6])
        report["missing_asset_preflight"] = {"fallback_xo": missing.last_sprite_count == 0 and missing.last_unit_count == 6,
                                             "reads": missing.assets.disk_reads}
        if not report["missing_asset_preflight"]["fallback_xo"]:
            raise RuntimeError("Fallback khi thiếu asset không đúng")
        cases = stress_cases(root)
        initial_reads = app.renderer.assets.disk_reads
        baseline_hash = hashlib.sha256((root / "ai.py").read_bytes()).hexdigest()
        initial_mode = app.renderer.mode
        pygame.event.clear()
        clock = pygame.time.Clock()
        start = last_end = perf_counter()
        next_job = 2.0
        next_progress = 30.0
        next_sample = 0.0
        active_request = None
        job_index = 0
        phase = -1
        while perf_counter() - start < seconds:
            dt = clock.tick(60) / 1000
            elapsed = perf_counter() - start
            desired_phase = int(elapsed // 20) % len(sizes)
            if desired_phase != phase:
                phase = desired_phase
                resize(sizes[phase])
            if elapsed >= next_job and not controller.thinking:
                metric, game, move = cases[job_index % len(cases)]
                controller.new_game()
                controller.game = deepcopy(game)
                controller.human_move(*move)
                if not controller.thinking:
                    raise RuntimeError("Không gửi được job Hard")
                active_request = (controller.generation, controller.pending.request_id)
                job_index += 1
                next_job = elapsed + 10
                # Resize thực tế trong lúc Hard pending, không áp dụng lại job cũ.
                resize(sizes[(phase + 1) % len(sizes)])
            was_thinking = controller.thinking
            events = pygame.event.get()
            # Bộ đo điều khiển game; vẫn cho người dùng resize hoặc đóng để dừng sớm.
            app.handle_events([e for e in events if e.type not in (pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN)
                               or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)])
            if not app.running:
                raise RuntimeError("Người dùng đóng phép đo trước khi đủ thời gian")
            controller.update(dt)
            app.renderer.present_events(controller.drain_events())
            app.fps = clock.get_fps()
            width, height = app.surface.get_size()
            key_size = f"{width}x{height}"
            render_start = perf_counter()
            if was_thinking:
                key = "hard_pending_" + key_size
                app.render()
                pygame.display.flip()
                if not controller.thinking:
                    if controller.ai_error:
                        raise RuntimeError(controller.ai_error)
                    hard_jobs.append({"token": active_request, "duration_ms": controller.last_ai_ms,
                                      "stats": controller.last_ai_stats})
            else:
                count = (6, 150, 225)[int(elapsed // 6) % 3]
                key = f"sprites_{count}_" + key_size
                render_view(views[count])
                if app.renderer.last_sprite_count != count:
                    raise RuntimeError("Số sprite thực vẽ không khớp fixture")
            end = perf_counter()
            frame_ms = (end - last_end) * 1000
            last_end = end
            frame_samples[key].append(frame_ms)
            draw_samples[key].append((end - render_start) * 1000)
            if was_thinking:
                hard_frames.append(frame_ms)
            if app.renderer.assets.disk_reads != initial_reads or app.renderer.mode != initial_mode:
                raise RuntimeError("Tải lại asset trong loop hoặc mode bị thay đổi")
            # Mỗi job thứ tư: Reset khi AI đang chạy, bảo đảm bàn mới vẫn rỗng.
            if controller.thinking and job_index % 4 == 0:
                old_token = (controller.generation, controller.pending.request_id)
                before = perf_counter()
                controller.new_game()
                reset_checks.append({"token": old_token, "handler_ms": (perf_counter() - before) * 1000})
                active_request = None
            if not controller.thinking and active_request is None and any(any(row) for row in controller.game.board):
                raise RuntimeError("Kết quả lỗi thời đã làm thay đổi bàn sau Reset")
            if elapsed >= next_sample:
                samples.append({"elapsed_seconds": elapsed, "cache": app.renderer.assets.cache_info,
                                "text_cache": len(app.renderer.text._cache), "working_set_bytes": memory_bytes()})
                next_sample = elapsed + 60
            if elapsed >= next_progress:
                print(f"Render soak: {elapsed:.1f}/{seconds:.1f}s; frames={sum(map(len, frame_samples.values()))}; hard={len(hard_jobs)}; cache_reads={initial_reads}", flush=True)
                next_progress = elapsed + 30
        report["elapsed_seconds"] = perf_counter() - start
        report["soak_10_minutes_completed"] = report["elapsed_seconds"] >= 600
        report["asset_reads_during_loop"] = app.renderer.assets.disk_reads - initial_reads
        report["final_cache"] = app.renderer.assets.cache_info
        report["ai_source_unchanged"] = hashlib.sha256((root / "ai.py").read_bytes()).hexdigest() == baseline_hash
        for reset in reset_checks:
            reset["late_result_received"] = tuple(reset["token"]) in observed_results
        report["late_results_all_discarded"] = all(item["late_result_received"] for item in reset_checks)
        # Thử Exit khi một job Hard thật đang pending.
        controller.new_game()
        _, game, move = cases[0]
        controller.game = deepcopy(game)
        controller.human_move(*move)
        before = perf_counter()
        app.close()
        report["exit_handler_ms_with_hard_pending"] = (perf_counter() - before) * 1000
        report["worker_alive_after_close"] = controller.worker.alive
        if report["worker_alive_after_close"] or not report["ai_source_unchanged"]:
            raise RuntimeError("Kiểm tra cuối không đạt")
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["elapsed_seconds"] = perf_counter() - start if start is not None else 0
    finally:
        app.close()
        pygame.quit()
    all_frames = [value for values in frame_samples.values() for value in values]
    report["overall_frame_ms"] = distribution(all_frames)
    report["overall_fps"] = 1000 / report["overall_frame_ms"]["average"] if all_frames else None
    report["hard_pending_frame_ms"] = distribution(hard_frames)
    report["scenarios"] = {}
    for key, values in sorted(frame_samples.items()):
        stats = distribution(values)
        report["scenarios"][key] = {"frame_ms": stats, "fps": 1000 / stats["average"],
                                    "render_and_present_ms": distribution(draw_samples[key])}
    report["resize_handler_ms"] = distribution(resize_samples)
    report["raw_frame_ms_by_scenario"] = dict(frame_samples)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("raw_frame_ms_by_scenario", "hard_jobs", "resource_samples", "reset_checks")},
                     indent=2, ensure_ascii=True), flush=True)
    return report


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "render_metrics.json")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("seconds phải dương")
    result = measure(args.seconds, args.output, args.headless)
    raise SystemExit(0 if result["status"] == "PASS" else 1)
