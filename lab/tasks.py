"""Single-client paired prompts. Redact generated text from measurement logs."""
import argparse
import hashlib
import json
import random
import time
import uuid
from urllib.request import Request, urlopen


TOPICS = (
    "CUDA Graphを使うと推論が速くなる理由", "行列積とメモリ帯域の関係",
    "GPUで並列処理するメリット", "小さいバッチで推論が遅くなる理由",
    "量子化でモデルが小さくなる仕組み", "トークンと文字数の違い",
    "KVキャッシュが必要な理由", "正規化を使う目的", "ストリーミング応答の利点",
    "ウォームアップが必要な理由", "平均値と中央値の使い分け", "投機的デコードの仕組み",
)


def cases():
    for j, topic in enumerate(TOPICS):
        rng = random.Random(2026+j)
        items = []
        for i in range(8):
            n = rng.randrange(100, 999)
            items.append((
                f"製品番号 {chr(65+j)}{i:03d}：検査済み、出荷可能",
                f"{i:02d},{n},SKU-{chr(65+j)},ok",
                f"計測点{i}の温度は{n / 10:.1f}度です。",
                f'item_{i} = "{n}-{j:02d}"',
            )[j % 4])
        target = "\n".join(items)
        yield "copy", j, "次の8行をそのまま転記してください。説明やコードブロックは不要です。\n"+target, target
        yield "prose", j, topic+"について、初めて学ぶ人に向けて具体例を交え、日本語で詳しく説明してください。", None


def ask(case, rep):
    task, ix, prompt, target = case
    # Let copy jobs finish naturally so truncation cannot look like a correct answer.
    body = dict(model="qwen-lab", temperature=0, max_tokens=256 if target else 128,
                stream=True, stream_options={"include_usage": True},
                messages=[dict(role="user", content=prompt)], cache_salt=uuid.uuid4().hex)
    req = Request("http://localhost:8000/v1/chat/completions",
                  data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0 = time.perf_counter()
    first = usage = reason = None
    parts = []
    with urlopen(req, timeout=90) as res:
        for line in res:
            if not line.startswith(b"data: ") or line.strip().endswith(b"[DONE]"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("SSE error")
            if event.get("usage"):
                usage = event["usage"]
            if event.get("choices"):
                item = event["choices"][0]
                reason = item.get("finish_reason") or reason
                txt = item["delta"].get("content")
                if txt:
                    first = first or time.perf_counter()
                    parts.append(txt)
    end = time.perf_counter()
    assert reason in ("stop", "length") and first and usage
    text = "".join(parts)
    return dict(task=task, ix=ix, rep=rep, first=round((first-t0)*1000, 3),
                total=round((end-t0)*1000, 3), tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"], reason=reason,
                match=(text.strip()==target and reason=="stop") if target else None,
                digest=hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    prompts = list(cases())
    for case in prompts[:2]:
        ask(case, -1)
    start = time.perf_counter()
    for rep in range(args.reps):
        order = prompts.copy()
        random.Random(73+rep).shuffle(order)
        for case in order:
            row = ask(case, rep)
            row.update(label=args.label, elapsed=round(time.perf_counter()-start, 3))
            print(json.dumps(row, separators=(",", ":")), flush=True)
