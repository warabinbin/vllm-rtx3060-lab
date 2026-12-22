"""Translate UTF-8 lines in order with bounded concurrency."""
import argparse
import asyncio
import sys
import aiohttp


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", choices=("en", "ja"), default="ja")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    target = "en" if args.src == "ja" else "ja"
    url = "http://127.0.0.1:8000/v1/completions"
    prefix = ("<|plamo:tag|>dataset<|plamo:msg|>translation"
              f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>{args.src}<|plamo:msg|>")
    suffix = f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target}<|plamo:msg|>"

    async with aiohttp.ClientSession() as session:
        async def translate(line):
            if not line:
                return ""
            if "<|plamo:" in line:
                raise ValueError("Reserved PFML3 tag")
            body = dict(model="plamo-translate", prompt=prefix+line+suffix, temperature=0,
                        max_tokens=1024, stop=["<|plamo:tag|>", "<|plamo:bos|>"])
            async with session.post(url, json=body) as response:
                if response.status != 200:
                    raise RuntimeError(await response.text())
                choice = (await response.json())["choices"][0]
                if choice["finish_reason"] == "length":
                    raise RuntimeError("Truncated output. Split the input line.")
                return choice["text"].strip()

        from itertools import islice
        while lines := list(islice(sys.stdin, args.jobs)):
            for result in await asyncio.gather(*(translate(line.strip()) for line in lines)):
                print(result, flush=True)


asyncio.run(main())
