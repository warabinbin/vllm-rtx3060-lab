"""Measure reuse of a shared 2112-token prefix, varying the last 16 tokens."""
import asyncio
import statistics
import uuid
import aiohttp
from sweep import one, base


async def main():
    async with aiohttp.ClientSession() as s:
        async with s.get(base+'/models') as r:
            model = (await r.json())['data'][0]['id']
        async def hits():
            async with s.get(base[:-3]+'/metrics') as response:
                return sum(float(line.split()[-1]) for line in (await response.text()).splitlines()
                           if line.startswith("vllm:prefix_cache_hits_total{"))
        await one(s, model, 55, 2128, output=8)
        for reuse in (False, True):
            salt = uuid.uuid4().hex
            await one(s, model, 0, 2128, output=8, shared=salt)
            before = await hits()
            results = []
            for i in range(1, 8):
                first, _ = await one(s, model, i, 2128, output=8,
                                     shared=salt if reuse else uuid.uuid4().hex)
                results.append(round(first, 1))
            print(model, reuse, 'median_ms', statistics.median(results),
                  'hits', await hits() - before, results)


asyncio.run(main())
