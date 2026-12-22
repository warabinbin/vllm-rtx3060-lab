"""Recompute statistics from the published JSON Lines, using only Python's stdlib."""
import json
import statistics as st
import sys
from pathlib import Path

from sustain import quantile, summarize


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sustained(rows):
    result = summarize(rows)
    points = [p for p in rows if p["kind"] == "sample"]
    assert len(points) == rows[0]["seconds"] + 1
    assert result["failures"] == 0 and result["n"] > 0
    assert all(a["tokens"] <= b["tokens"] for a, b in zip(points, points[1:]))
    assert all(0 < b["t"] - a["t"] < 3 for a, b in zip(points, points[1:]))
    events = [r for r in rows if r["kind"]=="request" and points[0]["t"] <= r["t"] < points[-1]["t"]]
    assert len(events) == len({r["seed"] for r in events})
    assert all(0 < r["first"] <= r["total"] and
               r["t"] + r["total"]/1000 < points[-1]["t"]+rows[0]["guard"] for r in events)
    result["first_within_2s_pct"] = round(100*sum(r["first"]<=2000 for r in events)/len(events), 2)
    by_client = {}
    for r in events:
        client = (r["seed"]-rows[0]["seed"]) % rows[0]["clients"]
        by_client.setdefault(client, set()).add(r["first"] <= 2000)
    result["clients_both_sides_of_2s"] = sum(len(v)==2 for v in by_client.values())
    ordered = sorted(r["first"] for r in events)
    result["central_first_ms"] = [round(ordered[i], 2)
                                  for i in ((len(ordered)-1)//2, len(ordered)//2)]
    result["avg_first_ms"] = round(st.mean(ordered), 2)
    result["avg_total_ms"] = round(st.mean(r["total"] for r in events), 2)
    intervals = []
    for a, b in zip(points[::60], points[60::60]):
        samples = [r for r in rows if r["kind"] == "request" and a["t"] <= r["t"] < b["t"]]
        intervals.append([round((b["tokens"]-a["tokens"])/(b["t"]-a["t"]), 1),
                          round(quantile([r["first"] for r in samples], .95), 1)])
    result["minute_rate_first_p95"] = intervals
    return result


def tasks(rows):
    result = {"seconds": rows[-1]["elapsed"]}
    for key in ("copy", "prose"):
        subset = [r for r in rows if r["task"] == key]
        assert len(subset) == len({(r["ix"],r["rep"]) for r in subset}) == 36
        result[key] = dict(n=len(subset),
                           first_ms=round(st.median(r["first"] for r in subset), 2),
                           total_ms=[round(quantile([r["total"] for r in subset], p), 1)
                                     for p in (.5, .95)],
                           tok_s=round(sum(r["tokens"] for r in subset)*1000 /
                                       sum(r["total"] for r in subset), 2),
                           stop=sum(r["reason"] == "stop" for r in subset),
                           match=sum(r["match"] is True for r in subset) if key=="copy" else None)
        if key == "copy":
            groups = {}
            for ix, name in enumerate(("product", "csv", "temperature", "assignment")):
                cases = [r for r in subset if r["ix"]%4 == ix]
                groups[name] = dict(match=sum(r["match"] for r in cases),
                                    tok_s=round(1000*sum(r["tokens"] for r in cases) /
                                                sum(r["total"] for r in cases), 1))
            result["formats"] = groups
    return result


def kernel(rows):
    result = {}
    for n in (48, 2048):
        cfg = next(r for r in rows if r["rows"]==n and r["kind"]=="config")
        pairs = [r for r in rows if r["rows"]==n and r["kind"]=="pair"]
        assert pairs[-1]["elapsed"] >= cfg["seconds"]-.01
        stats = {name:[round(quantile([r[name] for r in pairs], p), 3)
                       for p in (.5, .95)] for name in ("split", "fused")}
        result[n] = dict(seconds=pairs[-1]["elapsed"], pairs=len(pairs),
                         split=stats["split"], fused=stats["fused"],
                         wins_pct=round(sum(r["split"] > r["fused"] for r in pairs)
                                        /len(pairs)*100, 2), max_l2=cfg["max_rel_l2"])
    return result


if __name__ == "__main__":
    paths = list(map(Path, sys.argv[1:])) or sorted(Path("measurements").glob("*.jsonl"))
    if not paths:
        raise SystemExit("No measurements")
    for path in paths:
        data = read(path)
        fn = tasks if "task" in data[0] else kernel if "rows" in data[0] else sustained
        print(path.stem, json.dumps(fn(data)))
