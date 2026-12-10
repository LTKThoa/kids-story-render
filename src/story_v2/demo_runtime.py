"""Bounded FIFO admission and one killable model process for M8."""
from __future__ import annotations
from collections import deque
import multiprocessing as mp
import threading
import time
import uuid
from .demo_backend import worker


class RuntimeFailure(RuntimeError):
    pass


class ProcessRunner:
    def __init__(self, root, cfg):
        if any(not isinstance(cfg.get(key), (int, float)) or cfg[key] <= 0
               for key in ("load_timeout_seconds", "generation_timeout_seconds", "cancel_grace_seconds")):
            raise ValueError("Timeouts must be positive")
        self.root, self.cfg = str(root), cfg
        self.process = self.connection = None
        self.unavailable = False

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.join(self.cfg["cancel_grace_seconds"])
            if self.process.is_alive():
                self.process.kill()
                self.process.join(self.cfg["cancel_grace_seconds"])
            if self.process.is_alive():
                self.unavailable = True
                raise RuntimeFailure("worker_unavailable_restart_runtime")
            self.process.close()
            self.process = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            self.close()
            raise RuntimeFailure("generation_timeout")
        try:
            kind, payload = self.connection.recv()
        except (EOFError, OSError):
            self.close()
            raise RuntimeFailure("worker_disconnected") from None
        if kind == "error":
            self.close()
            raise RuntimeFailure(payload)
        return kind, payload

    def run(self, branch, fields, length, state):
        if self.unavailable:
            raise RuntimeFailure("worker_unavailable_restart_runtime")
        if self.process is None:
            context = mp.get_context("spawn")
            parent, child = context.Pipe()
            self.process = context.Process(target=worker, args=(child, self.root, self.cfg), daemon=True)
            self.process.start()
            child.close()
            self.connection = parent
        try:
            self.connection.send((branch, fields, length))
        except (BrokenPipeError, OSError):
            self.close()
            raise RuntimeFailure("worker_disconnected") from None
        state("loading")
        kind, cold = self._receive(self.cfg["load_timeout_seconds"])
        if kind != "loaded":
            self.close()
            raise RuntimeFailure("worker_protocol_error")
        state("busy")
        tick = time.perf_counter()
        kind, result = self._receive(self.cfg["generation_timeout_seconds"])
        if kind != "result":
            self.close()
            raise RuntimeFailure("worker_protocol_error")
        return {**result, "cold_load_seconds": cold, "generation_seconds": time.perf_counter() - tick}


class Runtime:
    def __init__(self, runner, max_waiting=3, wait_seconds=120):
        if type(max_waiting) is not int or max_waiting < 0 or wait_seconds <= 0:
            raise ValueError("Invalid queue configuration")
        self.runner, self.max_waiting, self.wait_seconds = runner, max_waiting, wait_seconds
        self.condition = threading.Condition()
        self.waiting, self.active = deque(), False
        self.state, self.model = "unloaded", None

    def _state(self, state):
        self.state = state

    def run(self, branch, fields, length):
        ticket = uuid.uuid4().hex
        tick = time.perf_counter()
        with self.condition:
            if self.active and len(self.waiting) >= self.max_waiting:
                raise RuntimeFailure("queue_full")
            self.waiting.append(ticket)
            while self.active or self.waiting[0] != ticket:
                remaining = self.wait_seconds - (time.perf_counter() - tick)
                if remaining <= 0:
                    self.waiting.remove(ticket)
                    self.condition.notify_all()
                    raise RuntimeFailure("queue_timeout")
                self.condition.wait(remaining)
            self.waiting.popleft()
            self.active = True
        try:
            # Worker giữ model cũ đến lượt yêu cầu mới; không đổi model từ callback dropdown.
            result = self.runner.run(branch, fields, length, self._state)
            self.model, self.state = branch, "ready"
            return {**result, "queue_seconds": time.perf_counter() - tick - result.get("generation_seconds", 0) - result.get("cold_load_seconds", 0)}
        except Exception:
            self.state = "error"
            raise
        finally:
            with self.condition:
                self.active = False
                self.condition.notify_all()

    def close(self):
        with self.condition:
            if self.active:
                raise RuntimeFailure("worker_busy")
            self.runner.close()
            self.state = "unloaded"
