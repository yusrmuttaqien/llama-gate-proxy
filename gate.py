#!/usr/bin/env python3
"""Queue admission proxy for a local inference engine.

The proxy sits in front of ninfer-all (ninfer) or basalt (adamant fork). Both serve
127.0.0.1:8080 by default and you run one at a time, so the upstream target never changes.

A request is forwarded as soon as the GPU can take it. The proxy parks a request in one case
only: the engine reports its model suspended and the GPU is at or above the VRAM threshold.
A parked request waits in a FIFO queue until the reading drops below the threshold, or until
--hold-timeout expires. A parked request that expires gets 503 with the reason in the body.

The proxy never resumes the model. Both engines wake on the next generation request, so a
forwarded request wakes the model itself. Parking while the model is suspended with no room
would otherwise deadlock, because the engine only wakes on a request and the request is what
waits. Once the room exists the request goes upstream and the engine's own wake runs.

The state probe differs per engine. Both probes are read-only and neither wakes the model.

  ninfer   GET  /v1/models/<id>/residency  ->  {"state": "resident" | "suspended"}
  basalt   GET  /health                    ->  {"loaded": bool, "loading": bool}

Every other state forwards: resident, suspended with room, loading, and an engine that is not
answering (the client sees the error instead of waiting).

Admission applies only to the routes that need the model resident. A request on any other path
is forwarded without waiting, whatever the engine state says. That matters for the routes that
free memory. The ComfyUI LLM Unload node asks the engine which models are loaded before it can
unload one, and it holds the run while it waits. If that listing waits behind the VRAM rule, the
prompt never reaches ComfyUI, so ComfyUI keeps its memory, so the reading the gate is waiting
for never drops. classify() names the routes that wake the model, forwards everything else, and
counts any path it recognises as neither so a new route on either engine announces itself.

VRAM comes from nvidia-smi. The reading only decides admission while the model is suspended,
because a suspended model has already released its memory and the wake needs the room back.
While the model is resident the reading is informational.

Run:
    source /mnt/AI/runners/gate/venv/bin/activate
    python /mnt/AI/runners/gate/gate.py --listen 0.0.0.0:8090 --upstream http://127.0.0.1:8080

Inspect:
    curl -s localhost:8090/_gate/status | jq

What the log carries. Every engine state change, every request the gate parks, admits after a
wait, or refuses, and every upstream failure. The access lines cover generation traffic and any
response with a status of 400 or above. The engine's own dashboard polls /metrics, /slots and
/api/logs once a second, and those lines are noise: the record worth having from a control call is
the error it caused, and forward() logs that. --access-log all restores every line, and
--access-log off silences the access log completely.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import dataclasses
import logging
import os
import sys
import time
from typing import Any, Callable

import aiohttp
from aiohttp import web
from aiohttp.web_log import AccessLogger
from multidict import CIMultiDict

LOG = logging.getLogger("gate")

REQUEST_SKIP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailer", "transfer-encoding", "upgrade", "host", "expect", "content-length",
})
RESPONSE_SKIP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailer", "transfer-encoding", "upgrade", "content-length",
})

CLIENT_GONE = "client gone"

# The routes that answer from the model, so the only ones admission applies to. Both engines
# speak the OpenAI shape, so this list is shared: ninfer's route table in docs/serving.md and
# adamant's tests in serve/tests/ both list these as the generation surface.
INFERENCE_PREFIXES = (
    "/v1/chat/completions",
    "/v1/completions",
    "/completion",              # llama.cpp native, also matches /completions
    "/v1/messages",
    "/v1/responses",
    "/v1/rerank",
    "/rerank",                  # also matches /reranking
    "/v1/systemone",
    "/v1/decisions",
)
# Checked before INFERENCE_PREFIXES. Two kinds live here. Some answer without loading the model,
# so parking them buys nothing: the token counters, the tokenizer, /apply-template, and the stored
# reads under /v1/responses/. The rest report state or release memory, so a client can be holding
# its own run on the answer, and that is the deadlock the gate must never cause.
NEVER_PARK_PREFIXES = (
    "/_gate/",
    "/health",                  # also matches /healthz
    "/metrics",
    "/props",
    "/api/",
    "/v1/models",               # also covers /residency and /suspend
    "/models",                  # llama.cpp router: the catalog and its lifecycle
    "/v1/status",
    "/v1/vram",
    "/v1/load",
    "/v1/unload",
    "/tokenize",
    "/detokenize",
    "/apply-template",
    "/v1/messages/count_tokens",
    "/v1/responses/input_tokens",
)


def classify(method: str, path: str) -> str:
    """Return inference, control, or unclassified for a request.

    Only inference is parked. Every generation route on both engines is a POST, and the reads that
    live under the same prefix, such as GET /v1/responses/{id}, are not. So a method other than
    POST cannot be a generation call and is never parked.

    An unclassified path is forwarded, because a gate that blocks what it does not know can hold a
    call that frees memory behind that same memory. It is counted and logged once per path, so the
    operator adds it to a list deliberately. Since only a POST can be unclassified, the alarm
    covers exactly the case that matters: a generation route that is missing from the list.
    """
    if method != "POST":
        return "control"
    if any(path.startswith(prefix) for prefix in NEVER_PARK_PREFIXES):
        return "control"
    if any(path.startswith(prefix) for prefix in INFERENCE_PREFIXES):
        return "inference"
    return "unclassified"


class QuietAccessLogger(AccessLogger):
    """Write access lines for generation traffic and for anything that failed.

    The gate forwards the engine dashboard's one-per-second polls of /metrics, /slots and
    /api/logs. A line for each of them pushes the state changes and the parked requests off the
    screen, and an access line for a control call only matters when that call failed.
    """

    def log(self, request: Any, response: Any, time: float) -> None:
        status = getattr(response, "status", 0) or 0
        if status >= 400 or request is None:
            super().log(request, response, time)
            return
        if classify(request.method, request.path) == "inference":
            super().log(request, response, time)


@dataclasses.dataclass
class Config:
    listen: str = "0.0.0.0:8090"
    upstream: str = "http://127.0.0.1:8080"
    engine: str = "auto"            # auto | ninfer | basalt
    model_id: str | None = None
    recheck: float = 2.0
    hold_timeout: float = 300.0     # 0 waits forever
    max_concurrency: int = 1
    vram_threshold: float = 50.0    # percent of the card's total memory
    vram_index: int = 0
    vram_source: str = "nvidia-smi"  # nvidia-smi | off
    probe_timeout: float = 4.0
    log_level: str = "info"
    access_log_mode: str = "inference"   # inference | all | off


@dataclasses.dataclass
class Waiter:
    seq: int = 0
    enqueued: float = 0.0
    granted: bool = False
    event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

    def parked_for(self) -> float:
        return time.monotonic() - self.enqueued


class Gate:
    """Admission state shared by the probe loop, the dispatch loop and every request."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.state = "starting"         # starting | awake | loading | suspended | unreachable
        self.engine: str | None = None if cfg.engine == "auto" else cfg.engine
        self.model_id: str | None = cfg.model_id
        self.vram_percent: float | None = None
        self.vram_sampled_at: float = 0.0
        self.last_error: str | None = None
        self.last_probe_at: float = 0.0
        self.inflight = 0
        self.queue: collections.deque[Waiter] = collections.deque()
        self.cond = asyncio.Condition()
        self.seq = 0
        self.counters = {
            "requests": 0, "admitted": 0, "parked": 0, "timed_out": 0, "abandoned": 0,
            "upstream_errors": 0, "control": 0, "unclassified": 0,
        }
        self.unclassified_paths: set[str] = set()
        self._session: aiohttp.ClientSession | None = None
        self._stop = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []

    # ---------------------------------------------------------------- lifecycle

    async def start(self, _app: web.Application | None = None) -> None:
        self._session = aiohttp.ClientSession(
            auto_decompress=False,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self.cfg.probe_timeout),
        )
        self._tasks = [
            asyncio.create_task(self._probe_loop(), name="gate-probe"),
            asyncio.create_task(self._dispatch_loop(), name="gate-dispatch"),
        ]

    async def stop(self, _app: web.Application | None = None) -> None:
        self._stop.set()
        async with self.cond:
            self.cond.notify_all()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        if self._session is not None:
            await self._session.close()

    # -------------------------------------------------------------------- probe

    async def _probe_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self._probe()
            except asyncio.CancelledError:
                raise
            except Exception as exc:                       # a probe must never kill the loop
                self.last_error = f"probe: {exc!r}"
                LOG.warning("probe failed: %r", exc)
            async with self.cond:
                self.cond.notify_all()
            await self._sleep(self.cfg.recheck)

    async def _probe(self) -> None:
        state, model = await self._engine_state()
        previous = self.state
        self.state = state
        if model:
            self.model_id = model
        self.last_probe_at = time.monotonic()

        stale = time.monotonic() - self.vram_sampled_at > 10.0
        if state != "awake" or stale:
            await self._sample_vram()

        if state != previous:
            LOG.info("state %s -> %s%s", previous, state, f" ({self.last_error})" if self.last_error else "")

    async def _fetch_json(self, url: str) -> tuple[int | None, Any, str | None]:
        try:
            async with self._session.get(
                url, timeout=aiohttp.ClientTimeout(total=self.cfg.probe_timeout)
            ) as response:
                body = await response.json(content_type=None)
                return response.status, body, None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            return None, None, exc.__class__.__name__

    async def _engine_state(self) -> tuple[str, str | None]:
        base = self.cfg.upstream.rstrip("/")
        status, health, error = await self._fetch_json(base + "/health")

        if isinstance(health, dict):
            if str(health.get("service", "")).lower() == "basalt" or "loaded" in health:
                self.engine = "basalt"
                self.last_error = None
                if health.get("loading"):
                    return "loading", health.get("model")
                return ("awake" if health.get("loaded") else "suspended"), health.get("model")
            if "version" in health or "status" in health:
                self.engine = "ninfer"                     # a health without `loaded` is ninfer's shape

        if self.engine == "basalt":
            if error:
                self.last_error = f"health unreachable: {error}"
            else:
                self.last_error = f"health answered {status}"
            return "unreachable", None

        # ninfer, or not identified yet. Residency is the only state probe, and it answers
        # while the model is suspended even where /health reports the server unavailable.
        state, model = await self._ninfer_residency(base)
        if state is not None:
            self.last_error = None
            return state, model
        if error:
            self.last_error = f"health unreachable: {error}"
        return "unreachable", None

    async def _ninfer_residency(self, base: str, retried: bool = False) -> tuple[str | None, str | None]:
        if not self.model_id:
            await self._discover_model(base)
        if not self.model_id:
            self.last_error = "ninfer reported no model id"
            return None, None
        url = f"{base}/v1/models/{self.model_id}/residency"
        status, body, error = await self._fetch_json(url)
        if status == 404 and not retried:
            LOG.info("model id %s is unknown to the engine, re-reading /v1/models", self.model_id)
            self.model_id = None
            return await self._ninfer_residency(base, retried=True)
        if status == 503:
            return "loading", self.model_id
        if status != 200:
            if self.last_error is None:
                self.last_error = f"residency answered {status}" if status else f"residency unreachable: {error}"
            return None, None
        state = str(body.get("state", "")).lower() if isinstance(body, dict) else ""
        if state == "resident":
            return "awake", self.model_id
        if state == "suspended":
            return "suspended", self.model_id
        self.last_error = f"residency reported {state or 'nothing'}"
        return None, None

    async def _discover_model(self, base: str) -> None:
        try:
            async with self._session.get(
                base + "/v1/models", timeout=aiohttp.ClientTimeout(total=self.cfg.probe_timeout)
            ) as response:
                if response.status != 200:
                    return
                body = await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return
        items = body.get("data") if isinstance(body, dict) else None
        if isinstance(items, list) and items and isinstance(items[0], dict):
            found = items[0].get("id")
            if isinstance(found, str) and found:
                self.model_id = found
                LOG.info("discovered model id %s", found)

    async def _sample_vram(self) -> None:
        if self.cfg.vram_source == "off":
            self.vram_percent = None
            return
        argv = [
            "nvidia-smi", "-i", str(self.cfg.vram_index),
            "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
            out, _ = await asyncio.wait_for(process.communicate(), 6.0)
        except (OSError, asyncio.TimeoutError) as exc:
            self.vram_percent = None
            self.last_error = f"nvidia-smi failed: {exc.__class__.__name__}"
            return
        line = out.decode("utf-8", "replace").strip().splitlines()
        if not line:
            self.vram_percent = None
            return
        try:
            used_s, total_s = (part.strip() for part in line[0].split(",")[:2])
            used, total = float(used_s), float(total_s)
        except ValueError:
            self.vram_percent = None
            return
        self.vram_percent = (used / total * 100.0) if total > 0 else None
        self.vram_sampled_at = time.monotonic()

    def vram_ok(self) -> bool:
        """True when the card has room for a wake. An unreadable figure does not block."""
        if self.vram_percent is None:
            return True
        return self.vram_percent < self.cfg.vram_threshold

    # ------------------------------------------------------------------- admit

    async def admit(self, alive: Callable[[], bool] | None = None) -> str | None:
        """Return None when the request may go upstream, else the reason it was refused.

        `alive` is polled while parked, because a client that hangs up does not cancel the
        handler. Without the poll that client keeps its slot and delays the queue.
        """
        waiter = Waiter()
        async with self.cond:
            self.seq += 1
            waiter.seq = self.seq
            waiter.enqueued = time.monotonic()
            self.queue.append(waiter)
            self.counters["parked"] += 1
            depth = len(self.queue)
            holding = not self._may_forward()
            state = self.state
            self.cond.notify_all()

        if holding or depth > 1:
            LOG.info("parked #%d (depth %d, state %s): %s", waiter.seq, depth, state, self._reason())

        timeout = self.cfg.hold_timeout
        deadline = None if not timeout or timeout <= 0 else time.monotonic() + timeout
        interval = max(0.1, min(1.0, self.cfg.recheck))
        try:
            while not waiter.granted:
                if alive is not None and not alive():
                    await self._forget(waiter)
                    self.counters["abandoned"] += 1
                    LOG.info("parked #%d abandoned by the client", waiter.seq)
                    return CLIENT_GONE
                window = interval
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    window = min(window, remaining)
                try:
                    await asyncio.wait_for(waiter.event.wait(), window)
                except (asyncio.TimeoutError, TimeoutError):
                    pass
        except BaseException:
            self._forget_now(waiter)                       # no await: cancellation must not interrupt it
            raise

        if waiter.granted:
            if waiter.parked_for() > 0.5:
                LOG.info("admitted #%d after %.1f s parked", waiter.seq, waiter.parked_for())
            return None

        await self._forget(waiter)
        self.counters["timed_out"] += 1
        reason = self._reason()
        LOG.warning("parked #%d refused after %.0f s: %s", waiter.seq, waiter.parked_for(), reason)
        return reason

    async def _forget(self, waiter: Waiter) -> None:
        """Drop a waiter from the queue, or give back the slot when it was already granted."""
        async with self.cond:
            self._forget_now(waiter)
            self.cond.notify_all()

    def _forget_now(self, waiter: Waiter) -> None:
        if waiter.granted:
            self.inflight = max(0, self.inflight - 1)
            return
        try:
            self.queue.remove(waiter)
        except ValueError:
            pass

    async def release(self) -> None:
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            self.cond.notify_all()

    def _reason(self) -> str:
        if self.state == "suspended" and not self.vram_ok():
            return (
                f"model suspended and vram {self.vram_percent:.1f}% is at or above the "
                f"{self.cfg.vram_threshold:.1f}% threshold"
            )
        if self.inflight >= self.cfg.max_concurrency:
            return f"{self.inflight} request(s) in flight, concurrency limit {self.cfg.max_concurrency}"
        return f"engine state {self.state}"

    def _may_forward(self) -> bool:
        """The single hold rule: a suspended model with no room on the card."""
        return not (self.state == "suspended" and not self.vram_ok())

    # ---------------------------------------------------------------- dispatch

    async def _dispatch_loop(self) -> None:
        while not self._stop.is_set():
            async with self.cond:
                while not self._stop.is_set():
                    if self.queue and self.inflight < self.cfg.max_concurrency and self._may_forward():
                        self._grant_one()
                        continue
                    await self.cond.wait()

    def _grant_one(self) -> None:
        waiter = self.queue.popleft()
        waiter.granted = True
        self.inflight += 1
        self.counters["admitted"] += 1
        waiter.event.set()

    # ------------------------------------------------------------------ helper

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), seconds)
        except (asyncio.TimeoutError, TimeoutError):
            pass

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "suspended": self.state == "suspended",
            "engine": self.engine,
            "model_id": self.model_id,
            "gate_open": self._may_forward(),
            "queue_depth": len(self.queue),
            "inflight": self.inflight,
            "vram_percent": None if self.vram_percent is None else round(self.vram_percent, 2),
            "vram_threshold": self.cfg.vram_threshold,
            "vram_ok": self.vram_ok(),
            "reason": self._reason(),
            "last_error": self.last_error,
            "last_probe_age_s": None if not self.last_probe_at else round(time.monotonic() - self.last_probe_at, 1),
            "counters": dict(self.counters),
            "config": {
                "upstream": self.cfg.upstream,
                "hold_timeout": self.cfg.hold_timeout,
                "recheck": self.cfg.recheck,
                "max_concurrency": self.cfg.max_concurrency,
                "vram_source": self.cfg.vram_source,
                "access_log_mode": self.cfg.access_log_mode,
            },
            "route_policy": {
                "inference": list(INFERENCE_PREFIXES),
                "never_park": list(NEVER_PARK_PREFIXES),
                "unclassified_paths": sorted(self.unclassified_paths),
            },
        }


# --------------------------------------------------------------------- proxying


def _client_present(request: web.Request) -> bool:
    transport = request.transport
    return transport is not None and not transport.is_closing()


async def forward(gate: Gate, request: web.Request) -> web.StreamResponse:
    config = gate.cfg
    url = config.upstream.rstrip("/") + request.path_qs

    headers = CIMultiDict()
    for name, value in request.headers.items():
        if name.lower() in REQUEST_SKIP_HEADERS:
            continue
        headers.add(name, value)
    peer = request.remote or ""
    existing = request.headers.get("X-Forwarded-For")
    headers["X-Forwarded-For"] = f"{existing}, {peer}" if existing else peer
    # Keep the client's Host. The engine's same-origin check for its control
    # routes (load, unload, monitor clear, pricing, vram, trim) compares the
    # Origin header against the Host header it sees, so a proxy-rewritten Host
    # makes every page origin look foreign and the buttons answer 403.
    host = request.headers.get("Host")
    if host:
        headers["Host"] = host

    body = await request.read() if request.can_read_body else None
    assert gate._session is not None

    try:
        upstream = await gate._session.request(
            request.method, url, headers=headers, data=body, allow_redirects=False
        )
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        gate.counters["upstream_errors"] += 1
        gate.last_error = f"upstream {exc.__class__.__name__}"
        LOG.warning("upstream %s %s failed: %r", request.method, request.path_qs, exc)
        return web.json_response(
            {"error": {"type": "gate_upstream_error", "message": str(exc), "gate": gate.snapshot()}},
            status=502,
        )

    out_headers = CIMultiDict()
    for name, value in upstream.headers.items():
        if name.lower() in RESPONSE_SKIP_HEADERS:
            continue
        out_headers.add(name, value)

    outgoing = web.StreamResponse(
        status=upstream.status, reason=upstream.reason, headers=out_headers
    )
    try:
        await outgoing.prepare(request)
        async for chunk in upstream.content.iter_any():
            await outgoing.write(chunk)
        await outgoing.write_eof()
    except asyncio.CancelledError:
        # A cancel must keep propagating: the server is shutting down or the
        # request was explicitly cancelled.
        if request.transport is not None:
            request.transport.close()
        raise
    except ConnectionResetError:
        # The client went away mid-response: tab closed, navigation, aborted
        # fetch. The transport is already closing, so there is nobody left to
        # answer. aiohttp's finish_response catches ConnectionError and records
        # a normal access line instead of an unhandled error, so return the
        # partial response rather than raising.
        if request.transport is not None:
            request.transport.close()
        return outgoing
    finally:
        upstream.release()
    return outgoing


async def handle(gate: Gate, request: web.Request) -> web.StreamResponse:
    if request.path.startswith("/_gate/"):
        return await gate_view(gate, request)

    gate.counters["requests"] += 1

    kind = classify(request.method, request.path)
    if kind != "inference":
        gate.counters[kind] += 1
        if kind == "unclassified" and request.path not in gate.unclassified_paths:
            gate.unclassified_paths.add(request.path)
            LOG.warning("unclassified route %s %s: forwarded without admission. Add it to "
                        "INFERENCE_PREFIXES if it needs the model resident.",
                        request.method, request.path)
        return await forward(gate, request)

    reason = await gate.admit(alive=lambda: _client_present(request))
    if reason == CLIENT_GONE:
        return web.Response(status=499)
    if reason is not None:
        return web.json_response(
            {
                "error": {
                    "type": "gate_timeout",
                    "message": (
                        f"the gate parked this request for {gate.cfg.hold_timeout:.0f} s "
                        f"and gave up: {reason}"
                    ),
                    "gate": gate.snapshot(),
                }
            },
            status=503,
            headers={"Retry-After": str(max(1, int(gate.cfg.recheck)))},
        )
    try:
        return await forward(gate, request)
    finally:
        await gate.release()


async def gate_view(gate: Gate, request: web.Request) -> web.Response:
    tail = request.path[len("/_gate/"):].strip("/")
    if tail == "status":
        return web.json_response(gate.snapshot())
    if tail == "health":
        return web.json_response({"status": "ok", "state": gate.state})
    return web.json_response(
        {"error": "unknown gate path", "paths": ["/_gate/status", "/_gate/health"]},
        status=404,
    )


def build_app(gate: Gate) -> web.Application:
    app = web.Application(client_max_size=1024 ** 3)
    app.router.add_route("*", "/{path:.*}", lambda request: handle(gate, request))
    app.on_startup.append(gate.start)
    app.on_cleanup.append(gate.stop)
    return app


# ------------------------------------------------------------------- arguments


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Park inference requests until the engine and the GPU can take them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--listen", default=os.environ.get("GATE_LISTEN", Config.listen),
                        help="HOST:PORT this proxy binds")
    parser.add_argument("--upstream", default=os.environ.get("GATE_UPSTREAM", Config.upstream),
                        help="base URL of the engine, both engines default to port 8080")
    parser.add_argument("--engine", default=Config.engine, choices=["auto", "ninfer", "basalt"],
                        help="which state probe to use; auto detects from /health")
    parser.add_argument("--model-id", default=None,
                        help="ninfer model alias for the residency path; auto reads /v1/models")
    parser.add_argument("--hold-timeout", type=float, default=Config.hold_timeout,
                        help="seconds a request may stay parked; 0 waits forever")
    parser.add_argument("--recheck", type=float, default=Config.recheck,
                        help="seconds between engine and VRAM checks")
    parser.add_argument("--max-concurrency", type=int, default=Config.max_concurrency,
                        help="requests allowed upstream at once")
    parser.add_argument("--vram-threshold", type=float, default=Config.vram_threshold,
                        help="hold while suspended if used VRAM is at or above this percent")
    parser.add_argument("--vram-index", type=int, default=Config.vram_index,
                        help="nvidia-smi GPU index")
    parser.add_argument("--vram-source", default=Config.vram_source, choices=["nvidia-smi", "off"],
                        help="where the used VRAM figure comes from")
    parser.add_argument("--probe-timeout", type=float, default=Config.probe_timeout,
                        help="seconds allowed for one state probe")
    parser.add_argument("--log-level", default=Config.log_level,
                        choices=["debug", "info", "warning", "error"])
    parser.add_argument("--access-log", dest="access_log_mode", default=Config.access_log_mode,
                        choices=["inference", "all", "off"],
                        help="which proxied requests get an access line. inference hides the "
                             "engine dashboard's own polling")
    args = parser.parse_args(argv)
    return Config(
        listen=args.listen, upstream=args.upstream, engine=args.engine, model_id=args.model_id,
        recheck=args.recheck, hold_timeout=args.hold_timeout, max_concurrency=args.max_concurrency,
        vram_threshold=args.vram_threshold, vram_index=args.vram_index, vram_source=args.vram_source,
        probe_timeout=args.probe_timeout, log_level=args.log_level,
        access_log_mode=args.access_log_mode,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper()),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    host, _, port_text = config.listen.rpartition(":")
    if not host or not port_text.isdigit():
        LOG.error("--listen needs HOST:PORT, got %r", config.listen)
        return 2
    port = int(port_text)

    gate = Gate(config)
    app = build_app(gate)

    LOG.info("gate %s -> %s (engine %s, hold %.0fs, recheck %.0fs, vram hold at %.0f%%, "
             "access log %s)", config.listen, config.upstream, config.engine, config.hold_timeout,
             config.recheck, config.vram_threshold, config.access_log_mode)
    if config.access_log_mode == "off":
        web.run_app(app, host=host, port=port, print=None, access_log=None)
    elif config.access_log_mode == "all":
        web.run_app(app, host=host, port=port, print=None)
    else:
        web.run_app(app, host=host, port=port, print=None, access_log_class=QuietAccessLogger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
