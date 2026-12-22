"""Closed-loop streaming clients. Fixed work per trial and no prefix reuse."""
import asyncio
import statistics as st
import sys
import time

import aiohttp
from sweep import one, base


async def main():
    async with aiohttp.ClientSession() as s:
        async with s.get(base + '/models') as r:
            model = (await r.json())['data'][0]['id']
        print(model, "clients, tok/s, first_ms, post_first_ms/token, total_ms, raw_tok/s")
        for n in map(int, sys.argv[1:] or (1, 8, 24)):
            async def client(j, trial):
                return [await one(s, model, 10000*trial+100*j+i, 64, 128) for i in range(2)]

            await asyncio.gather(*(one(s, model, 990000+j, 64, 16) for j in range(n)))
            metrics = []
            for trial in range(3):
                start = time.perf_counter()
                batches = await asyncio.gather(*(client(j, trial) for j in range(n)))
                elapsed = time.perf_counter()-start
                pairs = sum(batches, [])
                metrics.append((len(pairs)*128/elapsed, st.median(a for a,b in pairs),
                                st.median((b-a)/127 for a,b in pairs), st.median(b for a,b in pairs)))
            print(n, *(round(st.median(v),2) for v in zip(*metrics)),
                  [round(v[0],1) for v in metrics], flush=True)


asyncio.run(main())
