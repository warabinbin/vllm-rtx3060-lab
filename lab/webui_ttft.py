"""Run on the Windows host with Python and requests. Local single-user UI only."""
import json
import statistics
import time
import uuid

import requests


BASE = "http://127.0.0.1:3000"


def hits():
    response = requests.get("http://127.0.0.1:8000/metrics", timeout=10)
    response.raise_for_status()
    return sum(float(line.split()[-1]) for line in response.text.splitlines()
               if line.startswith("vllm:prefix_cache_hits_total{"))


def measure(session, salt):
    payload = dict(model="qwen-lab", messages=[dict(role="user", content="こんにちは")],
                   session_id="bench", stream=True, temperature=0, max_tokens=48,
                   stream_options={"include_usage": True}, cache_salt=salt)
    first = tokens = None
    start = time.perf_counter()
    with session.post(BASE + "/api/chat/completions", json=payload, stream=True, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line.endswith(b"[DONE]"):
                continue
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError(item["error"])
            if first is None and item.get("choices") and item["choices"][0].get("delta", {}).get("content"):
                first = (time.perf_counter() - start) * 1000
            if item.get("usage"):
                tokens = item["usage"]["prompt_tokens"]
    if first is None or tokens is None:
        raise RuntimeError("Missing text or usage")
    return first, tokens


with requests.Session() as session:
    auth = session.post(BASE + "/api/v1/auths/signin",
                        json=dict(email="admin@localhost", password="admin"), timeout=10)
    auth.raise_for_status()
    session.headers["Authorization"] = "Bearer " + auth.json()["token"]
    measure(session, uuid.uuid4().hex)
    for warm in (False, True):
        salt = uuid.uuid4().hex
        if warm:
            measure(session, salt)
        before = hits()
        results = [measure(session, salt if warm else uuid.uuid4().hex) for _ in range(7)]
        times, counts = zip(*results)
        print("warm" if warm else "cold", "input", sorted(set(counts)),
              "median_ms", round(statistics.median(times), 1), "cached_tokens", hits() - before,
              "samples_ms", [round(t, 1) for t in times])
