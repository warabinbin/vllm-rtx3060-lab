"""Single-client contrast: copying a list vs writing new text."""
import hashlib
import json
import statistics
import time
import uuid
from urllib.request import Request, urlopen


def counters():
    with urlopen("http://localhost:8000/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    return [sum(float(line.split()[-1]) for line in lines
                if line.startswith("vllm:spec_decode_num_" + key + "_total{"))
            for key in ("draft_tokens", "accepted_tokens")]


def run(prompt):
    body = dict(model="qwen-lab", messages=[dict(role="user", content=prompt)],
                max_tokens=128, temperature=0, ignore_eos=True, stream=True,
                stream_options={"include_usage": True}, cache_salt=uuid.uuid4().hex)
    req = Request("http://localhost:8000/v1/chat/completions",
                  data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text = ""
    first = None
    start = time.perf_counter()
    with urlopen(req, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip().endswith(b"[DONE]"):
                continue
            item = json.loads(line[6:])
            if item.get("usage"):
                usage = item["usage"]
            if item.get("choices"):
                chunk = item["choices"][0]["delta"].get("content")
                if chunk:
                    first = first or time.perf_counter()
                    text += chunk
    end = time.perf_counter()
    assert first and usage["completion_tokens"] == 128
    return ((first-start)*1000, (end-start)*1000, 128/(end-start),
            hashlib.sha256(text.encode()).hexdigest()[:12], usage["prompt_tokens"], text[:28])


for task, prompt in [
    ("copy", "以下の一覧を一字一句そのまま出力してください。前置き不要。\n" +
     "\n".join(f"製品番号 A{i:03d}：検査済み、出荷可能" for i in range(20))),
    ("prose", "CUDA Graphを使うと推論が速くなる理由を初心者向けに日本語で詳しく説明してください。"),
]:
    run(prompt)
    before = counters()
    results = [run(prompt) for _ in range(5)]
    after = counters()
    print(task, "first_ms total_ms tok/s", [round(statistics.median(c), 2)
          for c in list(zip(*results))[:3]], "rates", [round(v[2], 1) for v in results],
          "hashes", sorted({v[3] for v in results}), "input", results[0][4],
          "draft/accepted", [a-b for a,b in zip(after,before)], repr(results[0][5]))
