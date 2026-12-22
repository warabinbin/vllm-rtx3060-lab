"""Fixed time, continuously replenished clients. Run in the server container."""
import argparse
import asyncio
import json
import math
import statistics
import time



def quantile(values, q):
    if q == .5:
        return statistics.median(values)
    return sorted(values)[math.ceil(q * len(values)) - 1]


def summarize(rows):
    cfg, end = rows[0], rows[-1]
    assert cfg["kind"] == "config" and end["kind"] == "end"
    points = [r for r in rows if r["kind"] == "sample"]
    events = [r for r in rows if r["kind"] == "request" and
              points[0]["t"] <= r["t"] < points[-1]["t"]]
    span = points[-1]["t"] - points[0]["t"]
    result = dict(label=cfg["label"], seconds=round(span, 2), n=len(events),
                  tok_s=round((points[-1]["tokens"]-points[0]["tokens"])/span, 2),
                  preemptions=points[-1]["preempt"]-points[0]["preempt"],
                  failures=sum(r["kind"] == "error" for r in rows),
                  max_cache=round(max(p["cache"] for p in points), 4),
                  running=statistics.median(p["running"] for p in points),
                  waiting=statistics.median(p["waiting"] for p in points))
    for name in ("first", "total", "post"):
        values = [r[name] for r in events]
        result[name] = [round(quantile(values, q), 2) for q in (.5, .95, .99)]
    return result


async def run(args):
    import aiohttp
    from sweep import one, base
    rows = []
    def emit(kind, **kw):
        row = dict(kind=kind, **kw)
        rows.append(row)
        print(json.dumps(row, separators=(",", ":")), flush=True)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=args.clients+4),
                                     timeout=aiohttp.ClientTimeout(total=120)) as session:
        async def metrics():
            async with session.get(base[:-3]+"/metrics") as response:
                response.raise_for_status()
                lines = (await response.text()).splitlines()
            def value(key):
                matches = [l for l in lines if l.startswith("vllm:"+key+"{")]
                assert len(matches) == 1, key
                return float(matches[0].split()[-1])
            return dict(tokens=value("generation_tokens_total"), cache=value("kv_cache_usage_perc"),
                        running=value("num_requests_running"), waiting=value("num_requests_waiting"),
                        preempt=value("num_preemptions_total"))

        model = "qwen-lab"
        state = await metrics()
        assert not state["running"] and not state["waiting"], "Use an idle server"
        emit("config", **vars(args), start_utc=time.strftime("%FT%TZ", time.gmtime()))
        start = time.perf_counter()
        stop = asyncio.Event()

        async def client(j):
            await asyncio.sleep(j*2/args.clients)
            i = 0
            while not stop.is_set():
                seed = args.seed + i*args.clients+j
                t = time.perf_counter()-start
                try:
                    first, total = await one(session, model, seed, 64, 128)
                except Exception as exc:
                    emit("error", t=t, seed=seed, error=type(exc).__name__)
                    stop.set()
                    raise
                emit("request", t=round(t, 6), seed=seed, first=round(first, 4),
                     total=round(total, 4), post=round((total-first)/127, 4))
                i += 1

        async def sample():
            await asyncio.sleep(args.warm)
            origin = time.perf_counter()
            for tick in range(args.seconds+1):
                await asyncio.sleep(max(0, origin+tick-time.perf_counter()))
                data = await metrics()
                emit("sample", t=round(time.perf_counter()-start, 6), **data)
            # Keep all clients active while the last measured requests finish.
            await asyncio.sleep(args.guard)
            stop.set()

        await asyncio.gather(sample(), *(client(j) for j in range(args.clients)))
        emit("end", t=round(time.perf_counter()-start, 6))
        final = next(r["t"] for r in reversed(rows) if r["kind"] == "sample")
        assert all(r["total"] < args.guard*1000 for r in rows
                   if r["kind"] == "request" and r["t"] < final), "Increase --guard"
        import sys
        print(summarize(rows), file=sys.stderr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--clients", type=int, default=96)
    p.add_argument("--warm", type=int, default=60)
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--guard", type=int, default=45)
    p.add_argument("--seed", type=int, default=100000)
    asyncio.run(run(p.parse_args()))
