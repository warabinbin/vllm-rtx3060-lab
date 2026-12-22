"""BF16 residual + RMSNorm microbenchmark. No changes to vLLM dispatch."""
import random
import statistics
import argparse
import torch
import triton
import triton.language as tl
from rmsnorm import rms_kernel
from vllm_vs_triton import capture


@triton.jit
def add_norm(X, R, W, S, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0) * N + col
    valid = col < N
    x = tl.load(X + idx, valid, other=0.).to(tl.float32)
    r = tl.load(R + idx, valid, other=0.).to(tl.float32)
    w = tl.load(W + col, valid, other=0.).to(tl.float32)
    # Match a separate BF16 add, including the rounding before reduction.
    s = (x + r).to(tl.bfloat16)
    tl.store(S + idx, s, valid)
    a = s.to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, axis=0) / N + 1.e-6)
    tl.store(Y + idx, a * inv * w, valid)


@triton.jit
def exact2560(X, R, W, S, Y, FIVE: tl.constexpr, VECTOR: tl.constexpr):
    row = tl.program_id(0) * 2560
    # Keep partial sums in registers. Both decompositions cover exactly 2560.
    parts = ()
    total = 0.
    for i in tl.static_range(5 if FIVE else 2):
        if FIVE:
            col = i * 512 + tl.arange(0, 512)
        elif i == 0:
            col = tl.arange(0, 2048)
        else:
            col = 2048 + tl.arange(0, 512)
        x = tl.load(X + row + col).to(tl.float32)
        r = tl.load(R + row + col).to(tl.float32)
        s = (x + r).to(tl.bfloat16)
        tl.store(S + row + col, s)
        a = s.to(tl.float32)
        if FIVE and VECTOR:
            total += a * a
        else:
            total += tl.sum(a * a, axis=0)
        parts += ((col, a),)
    if FIVE and VECTOR:
        total = tl.sum(total, axis=0)
    inv = tl.rsqrt(total / 2560 + 1.e-6)
    for j in tl.static_range(5 if FIVE else 2):
        c, v = parts[j]
        w = tl.load(W + c).to(tl.float32)
        tl.store(Y + row + c, v * inv * w)


def benchmark(rows, tune=False):
    n = 2560
    x = torch.randn(rows, n, device='cuda', dtype=torch.bfloat16)
    r, s, y = [torch.empty_like(x) for _ in range(3)]
    w = torch.randn_like(x[0])
    r.normal_()

    def split():
        torch.add(x, r, out=s)
        rms_kernel[(rows,)](s, w, y, n, 4096, num_warps=4)

    ops = {'split4': split}
    for k in (2, 4, 8):
        ops[f'fused{k}'] = lambda k=k: add_norm[(rows,)](
            x, r, w, s, y, n, 4096, num_warps=k)
        if tune:
            for name, five, vec in [('five', True, False), ('two', False, False),
                                    ('vector', True, True)]:
                ops[f'{name}_{k}'] = lambda k=k, five=five, vec=vec: exact2560[(rows,)](
                    x, r, w, s, y, five, vec, num_warps=k)
    for op in ops.values():
        for _ in range(5):
            op()
    torch.cuda.synchronize()
    graphs = {key: capture(op, 64) for key, op in ops.items()}
    worst = 0.
    for scale in (1., .001):
        x.normal_().mul_(scale)
        r.normal_().mul_(scale)
        expected = x + r
        a = expected.float()
        ref = (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16()
        for replay in graphs.values():
            s.fill_(float('nan'))
            y.fill_(float('nan'))
            replay()
            torch.testing.assert_close(s, expected, atol=0, rtol=0)
            torch.testing.assert_close(y, ref, atol=.008, rtol=.008)
            worst = max(worst, ((y.float()-ref.float()).norm()/ref.float().norm()).item())
    x.normal_()
    r.normal_()
    rng = random.Random(42)
    samples = {key: [] for key in graphs}
    order = list(graphs)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(11):
        rng.shuffle(order)
        for key in order:
            replay = graphs[key]
            replay()
            start.record()
            for _ in range(8):
                replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end)*1000/512)
    print(rows, f'max_rel_L2={worst:.3g}',
          *(f'{k}={statistics.median(v):.3f}us' for k, v in samples.items()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for rows in (1, 48, 64, 2048):
            benchmark(rows, args.tune)
