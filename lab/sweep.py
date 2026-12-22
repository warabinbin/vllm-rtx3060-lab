"""Run inside the serving container. Compare identical token IDs per model."""
import asyncio
import json
import random
import statistics
import time
import uuid
import aiohttp

base = 'http://127.0.0.1:8000/v1'


async def one(s, model, seed, length=256, output=64, shared=None):
    rng = random.Random(seed)
    body = dict(model=model, prompt=[rng.randrange(1000, 20000) for _ in range(length)],
                stream=True, stream_options={'include_usage': True},
                temperature=0, ignore_eos=True, max_tokens=output, cache_salt=shared or uuid.uuid4().hex)
    if shared:
        prefix = random.Random(555)
        body['prompt'][:-16] = [prefix.randrange(1000, 20000) for _ in range(length-16)]
    start = time.perf_counter()
    first = None
    usage = {}
    async with s.post(base+'/completions', json=body) as r:
        if r.status != 200:
            raise RuntimeError(await r.text())
        async for line in r.content:
            if not line.startswith(b'data: ') or line.strip().endswith(b'[DONE]'):
                continue
            data = json.loads(line[6:])
            if data.get('choices') and data['choices'][0]['text'] and first is None:
                first = time.perf_counter()
            if data.get('usage'):
                usage = data['usage']
    assert first and usage['completion_tokens'] == output and usage['prompt_tokens'] == length, usage
    return (first-start)*1000, (time.perf_counter()-start)*1000


async def main():
    async with aiohttp.ClientSession() as s:
        async with s.get(base+'/models') as r:
            model = (await r.json())['data'][0]['id']
        print(model)
        jp = '会議は金曜日の午後3時に始まります。'
        if model == 'plamo-translate':
            path = '/completions'
            args = dict(prompt='<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>'+jp+'<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>',
                        stop=['<|plamo:tag|>', '<|plamo:bos|>'])
        else:
            path = '/chat/completions'
            args = dict(messages=[dict(role='user', content='英語に翻訳し、訳文だけ答えて。'+jp)],
                        chat_template_kwargs={'enable_thinking':False})
        async with s.post(base+path, json=dict(model=model, temperature=0,max_tokens=80,**args)) as r:
            item = (await r.json())['choices'][0]
            print(item.get('text') or item['message']['content'])
        for n in (1, 4, 8):
            async def batch(i):
                return await asyncio.gather(*(one(s, model, i*100+j) for j in range(n)))
            await batch(0)
            results = []
            for i in range(1, 6):
                start = time.perf_counter()
                b = await batch(i)
                results.append([n*64/(time.perf_counter()-start), *map(statistics.median,zip(*b))])
            print(n, 'tok/s, first_ms, total_ms', [round(statistics.median(c),2) for c in zip(*results)],
                  'rates', [round(row[0],1) for row in results],flush=True)


if __name__ == '__main__':
    asyncio.run(main())
