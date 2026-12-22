"""Timed randomized paired benchmarks of residual add and BF16 RMSNorm."""
import argparse
import json
import random
import time

import torch
from residual import add_norm
from rmsnorm import rms_kernel
from vllm_vs_triton import capture


def run(rows, seconds, warm, seed):
    n, slots = 2560, 8
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tensors = [torch.empty((slots, rows, n), device="cuda", dtype=torch.bfloat16)
               for _ in range(4)]
    x, r, s, y = tensors
    w = torch.randn_like(x[0, 0])
    x.normal_()
    r.normal_()

    def chain(mode):
        for a, b, c, d in zip(*tensors):
            if mode == "split":
                torch.add(a, b, out=c)
                rms_kernel[(rows,)](c, w, d, n, 4096, num_warps=4)
            else:
                add_norm[(rows,)](a, b, w, c, d, n, 4096, num_warps=4)

    graphs = {}
    worst = 0.
    for mode in ("split", "fused"):
        for _ in range(3):
            chain(mode)
        torch.cuda.synchronize()
        graphs[mode] = capture(lambda: chain(mode), 1)
        for scale in (1., .001):
            x.normal_().mul_(scale)
            r.normal_().mul_(scale)
            y.fill_(float("nan"))
            s.fill_(float("nan"))
            graphs[mode]()
            for a, b, c, d in zip(*tensors):
                ref = a + b
                torch.testing.assert_close(c, ref, rtol=0, atol=0)
                z = ref.float()
                expected = (z * torch.rsqrt(z.square().mean(-1, keepdim=True)+1e-6)
                            * w.float()).bfloat16()
                torch.testing.assert_close(d, expected, rtol=.008, atol=.008)
                worst = max(worst, ((d.float()-expected).norm()/expected.float().norm()).item())
    x.normal_()
    r.normal_()
    torch.cuda.synchronize()
    repeats = 8 if rows == 2048 else 512
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    order = list(graphs)

    def pair():
        rng.shuffle(order)
        data = {}
        for name in order:
            replay = graphs[name]
            replay()
            a.record()
            for _ in range(repeats):
                replay()
            b.record()
            b.synchronize()
            data[name] = round(a.elapsed_time(b)*1000/(slots*repeats), 5)
        return data

    t0 = time.perf_counter()
    while time.perf_counter()-t0 < warm:
        pair()
    start = time.perf_counter()
    print(json.dumps(dict(kind="config", rows=rows, seed=seed, slots=slots, repeats=repeats,
                          seconds=seconds, warm=warm, max_rel_l2=worst)), flush=True)
    while time.perf_counter()-start < seconds:
        data = pair()
        print(json.dumps(dict(kind="pair", rows=rows, elapsed=round(time.perf_counter()-start, 5),
                              **data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--warm", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for rows in (48, 2048):
            run(rows, args.seconds, args.warm, args.seed)
