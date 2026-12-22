"""FP16 microbenchmarks, independent of the running vLLM engine."""
import random
import statistics
import time

import torch
import triton
from rmsnorm import fused, reference


def capture(fn, x):
    # Called on a side stream after JIT warmup. Hold buffers for every replay.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(x)

    def replay():
        graph.replay()
        return out

    return replay


def trial(rows, depth, iterations):
    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    x = rand(rows, 1536)
    w = rand(1536)
    matrices = [rand(1536, 1536) / 80 for _ in range(depth)]

    def workload(a, norm):
        if not matrices:
            return norm(a, w)
        for m in matrices:
            a = a + norm(a, w) @ m
        return a

    def eager(a):
        return workload(a, reference)

    def custom(a):
        return workload(a, lambda v, weight: fused(v, weight, 4))

    compiled = torch.compile(eager, fullgraph=True, dynamic=False,
                             options={"triton.cudagraphs": False})
    for fn in (eager, custom, compiled):
        for _ in range(5):
            fn(x)
    torch.cuda.synchronize()
    variants = {
        "torch": lambda: eager(x),
        "torch+graph": capture(eager, x),
        "triton": lambda: custom(x),
        "triton+graph": capture(custom, x),
        "compile": lambda: compiled(x),
    }
    errors = dict.fromkeys(variants, 0.)
    for _ in range(2):
        x.normal_()  # new data at the same address
        expected = eager(x).float()
        for label, run in variants.items():
            actual = run().float()
            rel = ((actual - expected).norm() / expected.norm()).item()
            if not rel < 0.002:
                raise AssertionError((label, rows, depth, rel))
            errors[label] = max(errors[label], rel)

    samples = {key: [] for key in variants}
    order = list(variants)
    rng = random.Random(42)
    for _ in range(11):
        rng.shuffle(order)
        for key in order:
            run = variants[key]
            for _ in range(5):
                run()
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for _ in range(iterations):
                run()
            torch.cuda.synchronize()
            samples[key].append((time.perf_counter_ns() - start) / (1000 * iterations))
    for key, times in samples.items():
        q1, med, q3 = statistics.quantiles(times, n=4)
        print(f"{rows:4} {depth:2} {key:14} {med:8.2f} [{q1:7.2f}, {q3:7.2f}] {errors[key]:.2e}")


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    print("rows depth variant median_us [Q1, Q3] max_relative_L2")
    torch.manual_seed(42)
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for case in [(8, 0, 1000), (2048, 0, 100), (8, 4, 100)]:
            trial(*case)
