#!/usr/bin/env python3
"""Least-loaded HTTP load balancer for a fleet of SGLang replicas, with a fleet-wide cap.

Step 3 sends sustained traffic to N replicas through this proxy:

- Each generation request goes to the replica with the fewest requests in flight
  (ties: round robin), like a production router's least-load policy.
- At most --max-inflight generation requests are in service across the fleet; the rest
  wait here in arrival order. The benchmark client starts its timer before sending, so
  this wait is counted in E2E latency (a client-side cap would hide it).
- Responses stream through chunk by chunk, so time to first token is preserved.
- GET /lb_stats reports requests per replica, errors, queue waits, and the Little's law
  quantities: arrival rate (lambda), mean time in system (W) and the time-averaged number
  of requests in the system (L), so L = lambda x W can be checked against what happened.

  python bench/lb.py --port 30000 --max-inflight 5 --backend https://a.example --backend https://b.example
"""
import argparse
import asyncio
import itertools
import statistics
import time

from aiohttp import ClientSession, ClientTimeout, web

GENERATION_PATHS = {"/generate", "/v1/completions", "/v1/chat/completions"}
LB_STATE = web.AppKey("lb_state", dict)
SESSION = web.AppKey("session", ClientSession)
HOP_BY_HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}


class Picker:
    """Least outstanding requests; ties go round robin."""

    def __init__(self, backends):
        self.backends = list(backends)
        self.inflight = {b: 0 for b in self.backends}
        self.sent = {b: 0 for b in self.backends}
        self._turn = itertools.count()

    def pick(self) -> str:
        fewest = min(self.inflight.values())
        start = next(self._turn) % len(self.backends)  # rotate the starting point to spread ties
        rotated = self.backends[start:] + self.backends[:start]
        backend = next(b for b in rotated if self.inflight[b] == fewest)
        self.inflight[backend] += 1
        self.sent[backend] += 1
        return backend

    def release(self, backend: str) -> None:
        self.inflight[backend] -= 1


class LevelMeter:
    """Peak and time-weighted average of a count that goes up and down (e.g. requests in flight)."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.level = 0
        self.peak = 0
        self._area = 0.0
        self._start = None
        self._last = None

    def change(self, delta: int) -> None:
        now = self.clock()
        if self._start is None:
            self._start = self._last = now
        self._area += self.level * (now - self._last)
        self._last = now
        self.level += delta
        self.peak = max(self.peak, self.level)

    def average(self) -> float:
        if self._start is None or self._last == self._start:
            return 0.0
        return self._area / (self._last - self._start)


def percentile(values, q):
    """q-th percentile (0-100) by linear interpolation; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def build_app(backends, max_inflight, clock=time.monotonic, skip_first=0) -> web.Application:
    """skip_first: generation requests to forward without recording (the client's warmup)."""
    app = web.Application(client_max_size=64 * 1024 * 1024)
    state = {
        "picker": Picker(backends),
        "cap": asyncio.Semaphore(max_inflight),
        "max_inflight": max_inflight,
        "skip_first": skip_first,
        "seen": 0,                        # generation requests received, warmup included
        "in_system": LevelMeter(clock),   # arrived at the LB, response not finished (L)
        "in_service": LevelMeter(clock),  # dispatched to a replica (never above the cap)
        "arrivals": [],                   # arrival times of generation requests
        "time_in_system": [],             # W samples, seconds
        "queue_waits": [],                # seconds waited for the cap
        "errors": {b: 0 for b in backends},
    }
    app[LB_STATE] = state

    async def on_startup(app):
        app[SESSION] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30, sock_read=600))

    async def on_cleanup(app):
        await app[SESSION].close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    async def health(request):
        return web.json_response({"ok": True})

    async def lb_stats(request):
        return web.json_response(stats(state))

    app.router.add_get("/lb_health", health)
    app.router.add_get("/lb_stats", lb_stats)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


async def proxy(request: web.Request) -> web.StreamResponse:
    state = request.app[LB_STATE]
    clock = state["in_system"].clock
    body = await request.read()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
    generation = request.method == "POST" and request.path in GENERATION_PATHS

    if not generation:  # metadata calls (model list, server info): first replica, no accounting
        return await forward(request, state["picker"].backends[0], body, headers, state)

    counted = state["seen"] >= state["skip_first"]  # warmup requests are capped but not recorded
    state["seen"] += 1
    arrived = clock()
    if counted:
        state["arrivals"].append(arrived)
        state["in_system"].change(+1)
    await state["cap"].acquire()
    if counted:
        state["queue_waits"].append(clock() - arrived)
        state["in_service"].change(+1)
    backend = state["picker"].pick()
    try:
        return await forward(request, backend, body, headers, state)
    finally:
        state["picker"].release(backend)
        state["cap"].release()
        if counted:
            state["in_service"].change(-1)
            state["time_in_system"].append(clock() - arrived)
            state["in_system"].change(-1)


async def forward(request, backend, body, headers, state) -> web.StreamResponse:
    url = backend.rstrip("/") + request.path_qs
    try:
        async with request.app[SESSION].request(request.method, url, data=body, headers=headers) as upstream:
            response = web.StreamResponse(
                status=upstream.status,
                headers={k: v for k, v in upstream.headers.items() if k.lower() not in HOP_BY_HOP})
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
    except (OSError, asyncio.TimeoutError, Exception) as e:  # noqa: BLE001 - report, don't crash the LB
        state["errors"][backend] += 1
        return web.json_response({"error": f"{type(e).__name__}: {e}", "backend": backend}, status=502)


def stats(state) -> dict:
    """Counts per replica, queue waits, and Little's law: L (measured) vs lambda x W."""
    arrivals, w = state["arrivals"], state["time_in_system"]
    window = arrivals[-1] - arrivals[0] if len(arrivals) > 1 else 0.0
    rate = (len(arrivals) - 1) / window if window > 0 else None
    mean_w = statistics.fmean(w) if w else None
    waits = state["queue_waits"]
    return {
        "max_inflight": state["max_inflight"],
        "warmup_skipped": min(state["seen"], state["skip_first"]),
        "requests_per_replica": dict(state["picker"].sent),
        "errors_per_replica": dict(state["errors"]),
        "arrivals": len(arrivals),
        "completed": len(w),
        "littles_law": {
            "arrival_rate_per_s": rate,                      # lambda
            "mean_time_in_system_s": mean_w,                 # W (includes queue wait)
            "lambda_x_w": rate * mean_w if rate and mean_w else None,
            "measured_mean_in_system": state["in_system"].average(),  # L
            "peak_in_system": state["in_system"].peak,
            "measured_mean_in_service": state["in_service"].average(),
            "peak_in_service": state["in_service"].peak,
        },
        "queue_wait_s": {
            "waited_over_10ms": sum(1 for x in waits if x > 0.01),
            "p50": percentile(waits, 50), "p90": percentile(waits, 90),
            "p99": percentile(waits, 99), "max": max(waits) if waits else None,
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--max-inflight", type=int, required=True, help="fleet-wide cap on requests in service")
    ap.add_argument("--backend", action="append", required=True, help="replica base URL (repeat per replica)")
    ap.add_argument("--skip-first", type=int, default=0,
                    help="forward the first N generation requests without recording them (client warmup)")
    args = ap.parse_args()
    web.run_app(build_app(args.backend, args.max_inflight, skip_first=args.skip_first),
                host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
