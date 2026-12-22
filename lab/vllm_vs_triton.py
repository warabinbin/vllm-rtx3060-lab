"""Compare standalone vLLM RMSNorm with the lab's Triton kernel."""
import random
import statistics
import time

import torch
from vllm import _custom_ops
from rmsnorm import reference, rms_kernel


def capture(fn, count):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(count):
            fn()
    return graph.replay


def benchmark(rows):
    x = torch.randn(rows, 1536, device="cuda", dtype=torch.float16)
    w = torch.randn_like(x[0])
    y = torch.empty_like(x)
    grid = rms_kernel[(rows,)]
    kernels = {"vllm": lambda: _custom_ops.rms_norm(y, x, w, 1e-6)}
    for warps in (2, 4, 8):
        kernels[f"triton{warps}"] = lambda n=warps: grid(
            x, w, y, 1536, 2048, num_warps=n)
    for fn in kernels.values():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    modes = {"direct": kernels,
             "graph": {k: capture(f, 1) for k, f in kernels.items()},
             "graph64": {k: capture(f, 64) for k, f in kernels.items()}}
    worst = 0
    for scale in (1., 0.001):
        x.normal_().mul_(scale)
        expected = reference(x, w)
        for funcs in modes.values():
            for fn in funcs.values():
                y.fill_(float("nan"))
                fn()
                torch.testing.assert_close(y, expected, rtol=0.002, atol=0.002)
                worst = max(worst, ((y.float()-expected).norm()/expected.float().norm()).item())
    x.normal_()
    print(f"rows={rows} max_relative_L2={worst:.3g}")
    rng = random.Random(42)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for mode, funcs in modes.items():
        batch = 64 if mode == "graph64" else 1
        repeats = (256 if rows >= 1024 else 1024) // batch
        samples = {k: [] for k in kernels}
        order = list(kernels)
        for _ in range(11):
            rng.shuffle(order)
            for key in order:
                run = funcs[key]
                for _ in range(3):
                    run()
                torch.cuda.synchronize()
                if batch > 1:
                    start.record()
                else:
                    t = time.perf_counter_ns()
                for _ in range(repeats):
                    run()
                if batch > 1:
                    end.record()
                    end.synchronize()
                    us = start.elapsed_time(end) * 1000
                else:
                    torch.cuda.synchronize()
                    us = (time.perf_counter_ns() - t) / 1000
                samples[key].append(us / (batch * repeats))
        print(mode, " ".join(f"{key}={statistics.median(v):.3f}" for key,v in samples.items()))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for rows in (1, 8, 16, 256, 2048):
            benchmark(rows)
