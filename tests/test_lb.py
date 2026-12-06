import asyncio

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from bench import lb


def test_picker_sends_to_least_loaded_then_round_robin():
    picker = lb.Picker(["a", "b", "c"])
    assert [picker.pick() for _ in range(3)] == ["a", "b", "c"]  # all tied at 0
    picker.release("b")
    assert picker.pick() == "b"  # only b has fewer in flight
    assert picker.sent == {"a": 1, "b": 2, "c": 1}


def test_level_meter_time_weighted_average_and_peak():
    now = [0.0]
    meter = lb.LevelMeter(clock=lambda: now[0])
    meter.change(+1)          # t=0: 1
    now[0] = 2.0
    meter.change(+1)          # t=2: 2
    now[0] = 3.0
    meter.change(-2)          # t=3: 0
    assert meter.peak == 2
    assert meter.average() == (1 * 2 + 2 * 1) / 3


def test_percentile_interpolates():
    assert lb.percentile([], 50) is None
    assert lb.percentile([1, 2, 3, 4], 50) == 2.5
    assert lb.percentile([5], 99) == 5


def _fake_replica(name, active, peak, delay=0.05):
    async def generate(request):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(delay)
        active[0] -= 1
        return web.json_response({"replica": name, "echo": await request.json()})

    app = web.Application()
    async def models(request):
        return web.json_response({"data": [name]})

    app.router.add_post("/generate", generate)
    app.router.add_get("/v1/models", models)
    return app


def test_proxy_caps_fleet_inflight_balances_and_records_littles_law():
    async def scenario():
        active, peak = [0], [0]
        servers = [TestServer(_fake_replica(n, active, peak)) for n in ("r0", "r1")]
        for s in servers:
            await s.start_server()
        urls = [str(s.make_url("")) for s in servers]
        client = TestClient(TestServer(lb.build_app(urls, max_inflight=3, skip_first=2)))
        await client.start_server()
        try:
            for _ in range(2):  # warmup: forwarded, not recorded
                assert (await client.post("/generate", json={"w": 1})).status == 200
            responses = await asyncio.gather(*[client.post("/generate", json={"i": i}) for i in range(12)])
            bodies = [await r.json() for r in responses]
            assert all(r.status == 200 for r in responses)
            assert sorted(b["echo"]["i"] for b in bodies) == list(range(12))
            models = await client.get("/v1/models")
            assert (await models.json())["data"] == ["r0"]  # metadata goes to the first replica
            stats = await (await client.get("/lb_stats")).json()
        finally:
            await client.close()
            for s in servers:
                await s.close()
        return peak[0], stats

    peak, stats = asyncio.run(scenario())
    assert peak <= 3                                    # never more than the cap in service
    assert stats["warmup_skipped"] == 2
    assert stats["arrivals"] == stats["completed"] == 12
    assert sum(stats["requests_per_replica"].values()) == 14  # warmup included in routing counts
    assert min(stats["requests_per_replica"].values()) >= 6   # spread across both replicas
    assert stats["littles_law"]["peak_in_service"] <= 3
    assert stats["littles_law"]["peak_in_system"] == 12       # 9 waited at the cap
    assert stats["queue_wait_s"]["waited_over_10ms"] >= 9


def test_unreachable_replica_returns_502_and_counts_error():
    async def scenario():
        client = TestClient(TestServer(lb.build_app(["http://127.0.0.1:9"], max_inflight=1)))
        await client.start_server()
        try:
            resp = await client.post("/generate", json={})
            stats = await (await client.get("/lb_stats")).json()
            return resp.status, stats
        finally:
            await client.close()

    status, stats = asyncio.run(scenario())
    assert status == 502
    assert stats["errors_per_replica"] == {"http://127.0.0.1:9": 1}
    assert stats["completed"] == 1
