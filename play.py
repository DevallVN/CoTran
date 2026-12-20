"""Entrypoint GUI riêng. main.py tiếp tục là entrypoint kiểm thử."""

from pathlib import Path


def main():
    import argparse
    import logging
    import os

    root = Path(__file__).resolve().parent
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(filename=log_dir / "gui.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    try:
        parser = argparse.ArgumentParser(description="CoTran Rendering Prototype V0.2")
        parser.add_argument("--render-mode", choices=("xo", "sprites"), default="xo")
        args = parser.parse_args()
        from app import run
        run(render_mode=args.render_mode)
        return 0
    except Exception:
        logging.exception("Không khởi chạy được CoTran")
        message = ("CoTran chưa thể khởi chạy.\n\n"
                   "Hãy chạy SETUP-COTRAN.cmd để kiểm tra môi trường.\n"
                   "Chi tiết lỗi được lưu tại logs/gui.log.")
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "CoTran", 0x10)
        return 1


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
