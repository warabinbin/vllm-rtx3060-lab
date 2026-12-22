"""Standalone RMSNorm experiment. Does not modify the running model."""
import torch
import triton
import triton.language as tl


@triton.jit
def rms_kernel(X, W, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * N + col
    mask = col < N
    x = tl.load(X + offset, mask, other=0.).to(tl.float32)
    w = tl.load(W + col, mask, other=0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / N + 1.e-6)
    tl.store(Y + offset, x * scale * w, mask)


def reference(x, w):
    a = x.float()
    return (a * torch.rsqrt((a * a).mean(-1, keepdim=True) + 1.e-6) * w.float()).half()


def fused(x, w, warps):
    rows, n = x.shape
    y = torch.empty_like(x)
    rms_kernel[(rows,)](x, w, y, n, triton.next_power_of_2(n), num_warps=warps)
    return y


if __name__ == "__main__":
    torch.manual_seed(42)
    print("rows  implementation  median_us")
    for rows in (8, 2048):
        x = torch.randn(rows, 1536, device="cuda", dtype=torch.float16)
        w = torch.randn(1536, device="cuda", dtype=torch.float16)
        expected = reference(x, w)
        for warps in (0, 2, 4, 8):
            def run():
                return fused(x, w, warps) if warps else reference(x, w)

            torch.testing.assert_close(run(), expected, atol=0.002, rtol=0.002)
            us = 1000 * triton.testing.do_bench(run, warmup=20, rep=100, return_mode="median")
            label = f"triton-{warps}w" if warps else "torch-eager"
            print(f"{rows:4}  {label:14}  {us:9.2f}")
