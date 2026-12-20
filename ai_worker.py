"""Một worker process chạy AI; không import hay gọi Pygame trong worker.

Chỉ một yêu cầu đang chạy và một yêu cầu chờ mới nhất. Reset có thể bỏ
yêu cầu chờ; yêu cầu đang chạy trả về với generation cũ để controller bỏ.
Pipe chỉ nhận một snapshot nhỏ khi worker rảnh, tránh tích lũy hàng đợi.
"""

from dataclasses import asdict, dataclass
import multiprocessing as mp
from time import perf_counter

from ai import MinimaxAI, create_ai
from game import CaroGame


@dataclass(frozen=True)
class AIRequest:
    generation: int
    request_id: int
    level: str
    snapshot: CaroGame


@dataclass(frozen=True)
class AIResult:
    generation: int
    request_id: int
    move: tuple[int, int] | None = None
    error: str | None = None
    duration_ms: float = 0.0
    stats: dict | None = None


def _worker_main(connection):
    ai = None
    session = None
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None:
                break
            start = perf_counter()
            try:
                key = (request.generation, request.level)
                if key != session:
                    ai = create_ai(request.level)  # Giữ nguyên cấu hình AI đã đóng băng.
                    session = key
                move = ai.choose_move(request.snapshot)
                stats = asdict(ai.last_stats) if isinstance(ai, MinimaxAI) else None
                result = AIResult(request.generation, request.request_id, move,
                                  duration_ms=(perf_counter() - start) * 1000, stats=stats)
            except Exception as exc:
                result = AIResult(request.generation, request.request_id,
                                  error=f"{type(exc).__name__}: {exc}")
            try:
                connection.send(result)
            except (BrokenPipeError, EOFError, OSError):
                break
    finally:
        connection.close()


class AIWorker:
    def __init__(self):
        self._context = mp.get_context("spawn")
        self._process = None
        self._connection = None
        self._inflight = None
        self._queued = None
        self.closed = False
        self._start()

    @property
    def alive(self):
        return self._process is not None and self._process.is_alive()

    def _start(self):
        if self._connection is not None:
            self._connection.close()
        if self._process is not None:
            self._process.join(timeout=0)
            self._process.close()
        parent, child = self._context.Pipe()
        self._connection = parent
        self._process = self._context.Process(target=_worker_main, args=(child,), daemon=True)
        try:
            self._process.start()
        except Exception:
            parent.close()
            self._process.close()
            self._process = None
            self._connection = None
            raise
        finally:
            child.close()

    def _send(self, request):
        self._connection.send(request)
        self._inflight = request

    def submit(self, request):
        if self.closed:
            raise RuntimeError("Worker đã đóng")
        if not self.alive:
            self._inflight = self._queued = None
            self._start()
        if self._inflight is None:
            self._send(request)
        else:
            self._queued = request

    def cancel_pending(self):
        self._queued = None

    def poll(self):
        if self.closed:
            return []
        results = []
        try:
            if self._connection.poll():
                results.append(self._connection.recv())
                self._inflight = None
            if not self.alive:
                raise EOFError("Worker đã dừng")
            if self._inflight is None and self._queued is not None:
                request, self._queued = self._queued, None
                self._send(request)
        except (EOFError, BrokenPipeError, OSError) as exc:
            for request in (self._inflight, self._queued):
                if request is not None:
                    results.append(AIResult(request.generation, request.request_id, error=str(exc)))
            self._inflight = self._queued = None
        return results

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._queued = self._inflight = None
        if self.alive:
            self._process.terminate()
        if self._process is not None:
            self._process.join(timeout=0.2)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=0.2)
            if not self._process.is_alive():
                self._process.close()
                self._process = None
        if self._connection is not None:
            self._connection.close()
