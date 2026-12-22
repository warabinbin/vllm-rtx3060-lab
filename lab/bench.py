"""Measure the local vLLM streaming API with fixed-length generations."""
import asyncio
import json
import random
import time
from statistics import median

import aiohttp


async def request(session, prompt):
    payload = dict(model="qwen-lab", prompt=prompt, temperature=0,
                   max_tokens=128, ignore_eos=True, stream=True,
                   stream_options={"include_usage": True})
    start = time.perf_counter()
    first = None
    count = 0
    async with session.post("http://127.0.0.1:8000/v1/completions", json=payload) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            data = json.loads(line[6:])
            if first is None and data.get("choices") and data["choices"][0]["text"]:
                first = time.perf_counter()
            if data.get("usage"):
                count = data["usage"]["completion_tokens"]
    if count != 128 or first is None:
        raise RuntimeError("Incomplete generation")
    return (first - start) * 1000, (time.perf_counter() - start) * 1000, count


async def main():
    # Different token IDs avoid prefix-cache hits between trials.
    rng = random.Random()
    async with aiohttp.ClientSession() as session:
        await request(session, [42] * 256)
        print("concurrency  first_text_ms(p50)  total_ms(p50)  output_tok/s")
        for concurrency in (1, 4, 8):
            prompts = [[rng.randrange(1000, 30000) for _ in range(256)] for _ in range(24)]
            gate = asyncio.Semaphore(concurrency)

            async def run(prompt):
                async with gate:
                    return await request(session, prompt)

            start = time.perf_counter()
            results = await asyncio.gather(*(run(prompt) for prompt in prompts))
            elapsed = time.perf_counter() - start
            first, total, tokens = zip(*results)
            print(f"{concurrency:11} {median(first):19.1f} {median(total):14.1f} "
                  f"{sum(tokens)/elapsed:13.1f}", flush=True)


asyncio.run(main())
