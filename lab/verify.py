"""Check mixed, concurrent Japanese requests and exact-prefix isolation."""
import asyncio
import sys
import uuid
import aiohttp
from sweep import base


async def main():
    async with aiohttp.ClientSession() as session:
        async def ask(prompt, salt):
            payload = dict(model="qwen-lab", temperature=0, max_tokens=32, cache_salt=salt,
                           messages=[{"role": "user", "content": prompt}])
            async with session.post(base + "/chat/completions", json=payload) as r:
                r.raise_for_status()
                result = (await r.json())["choices"][0]
                assert result["finish_reason"] == "stop", result
                return result["message"]["content"].strip()

        salt = uuid.uuid4().hex
        prefix = "次の番号をそのまま答えてください。番号以外は出力しないでください。\n"
        count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
        if not 1 <= count <= 96:
            raise ValueError("Expected 1 to 96 simultaneous IDs")
        ids = [str(38104 + 17*i) for i in range(count)]
        outputs = await asyncio.gather(*(ask(prefix + key, salt) for key in ids))
        assert outputs == ids, outputs
        print(f"{count}/{count} distinct IDs correct")

        doc = "番号は7285、都市は大阪、月は4月です。\n" + "検査結果は正常でした。\n"*240
        for q, want in [("番号", "7285"), ("都市", "大阪"), ("月", "4月")]:
            prompt = doc + q + "は何ですか？答えだけ返してください。"
            cold = await ask(prompt, uuid.uuid4().hex)
            warm = await ask(prompt, salt)
            print(q, cold, warm)
            assert cold == warm and want in "".join(warm.split())


asyncio.run(main())
