"""Bounded read-only ComfyUI API client (stdlib only, loopback HTTP)."""
import json, re, urllib.parse, urllib.request
from typing import Any, Callable, NamedTuple

MAX_OUTPUT = 64 * 1024 * 1024

class ComfyError(RuntimeError):
    pass

class Queue(NamedTuple):
    running: int
    pending: int
    idle = property(lambda self: self.running == 0 and self.pending == 0)

class ComfyClient:
    """Loopback-only transport; with ``sandbox_only`` a fake ``opener`` may serve http://mock.invalid."""
    def __init__(self, base_url: str = "http://127.0.0.1:8188", opener: Callable[..., Any] | None = None, sandbox_only: bool = False) -> None:
        u = urllib.parse.urlsplit(base_url)
        mock = sandbox_only and opener is not None and u.hostname == "mock.invalid"
        if u.scheme != "http" or not (u.hostname in {"127.0.0.1", "localhost"} or mock) or u.username or u.password or u.query or u.fragment or u.path not in {"", "/"} or not (u.port or mock):
            raise ComfyError("Only explicit loopback HTTP ComfyUI endpoints are permitted")
        self.base_url, self.opener = base_url.rstrip("/"), opener or urllib.request.urlopen

    def _open(self, route: str, timeout: int):
        return self.opener(urllib.request.Request(self.base_url + route, method="GET"), timeout=timeout)

    def _get(self, route: str, timeout: int = 15) -> dict:
        if not route.startswith("/") or route.startswith("//") or ".." in route:
            raise ComfyError("Unsafe ComfyUI GET route")
        with self._open(route, timeout) as resp:
            try:
                data = json.load(resp)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ComfyError("Malformed ComfyUI JSON response") from exc
        if not isinstance(data, dict):
            raise ComfyError("ComfyUI response must be a JSON object")
        return data

    def queue_snapshot(self) -> dict:
        validate_queue(r := self._get("/queue"))
        return r

    def history(self, *, max_items: int = 100000) -> dict:
        if not 1 <= max_items <= 100000:
            raise ComfyError("Invalid history bound")
        if len(items := self._get(f"/history?max_items={max_items}", timeout=45)) >= max_items:
            raise ComfyError("Potentially truncated ComfyUI history")
        return items

    def prompt_history(self, prompt_id: str) -> dict:
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id):
            raise ComfyError("Invalid prompt ID")
        return self._get("/history/" + prompt_id, timeout=20)

    def output_bytes(self, *, filename: str, subfolder: str = "", storage: str = "output") -> bytes:
        if storage not in {"output", "temp"} or not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,255}", filename):
            raise ComfyError("Invalid or unsafe output filename")
        if subfolder and (subfolder.startswith(("/", "\\")) or any(p in {"", ".", ".."} for p in subfolder.replace("\\", "/").split("/"))):
            raise ComfyError("Unsafe output subfolder")
        q = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": storage})
        with self._open("/view?" + q, 30) as resp:
            if len(data := resp.read(MAX_OUTPUT + 1)) > MAX_OUTPUT:
                raise ComfyError("Output exceeds 64 MiB")
        return data

def validate_queue(queue: dict) -> Queue:
    if not isinstance(queue, dict) or not all(isinstance(queue.get(k), list) for k in ("queue_running", "queue_pending")):
        raise ComfyError("Malformed ComfyUI queue")
    return Queue(len(queue["queue_running"]), len(queue["queue_pending"]))

def require_idle(queue: dict) -> Queue:
    if not (snap := validate_queue(queue)).idle:
        raise ComfyError(f"ComfyUI queue not idle: {snap.running}/{snap.pending}")
    return snap
