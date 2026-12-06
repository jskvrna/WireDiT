"""Fused Triton kernel for ``scene_encoder.masked_fps`` (priority-masked farthest-point sampling).

One program per batch row keeps the row's points and running distances in registers for all
n_pool iterations, so a call is ONE kernel launch instead of ~6 launches per iteration. It must
select exactly the indices of the torch loop: distances use the same subtraction, the squared-sum
rounding of torch's ``(xyz - p).norm(dim=-1)`` (``sqdist``, verified bitwise by
``tools/infer_bench.py fpsbench``) and an IEEE square root; argmax ties go to the left-most index.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def sqdist(dx, dy, dz):
    # torch's (xyz - p).norm(dim=-1) on CUDA reduces the 3 squares with a warp shuffle tree, i.e.
    # (x*x + z*z) + y*y, each step rounded (no fma); the kernel is compiled with enable_fp_fusion=False
    # so this is reproduced bit for bit (tools/infer_bench.py fpsbench checks it).
    return (dx * dx + dz * dz) + dy * dy


@triton.jit
def _fps_kernel(xyz_ptr, mask_ptr, nprio_ptr, out_ptr, N, n_pool, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    inb = offs < N
    base = xyz_ptr + b * N * 3
    x = tl.load(base + offs * 3, mask=inb, other=0.0)
    y = tl.load(base + offs * 3 + 1, mask=inb, other=0.0)
    z = tl.load(base + offs * 3 + 2, mask=inb, other=0.0)
    free = tl.load(mask_ptr + b * N + offs, mask=inb, other=0) == 0  # non-priority point (or padding)
    n_prio = tl.load(nprio_ptr + b)
    dist = tl.where(inb, 1e10, float("-inf"))  # padding lanes can never win
    for k in range(n_pool):
        score = tl.where(free & (n_prio > k), -1e10, dist)
        idx = tl.argmax(score, axis=0)
        tl.store(out_ptr + b * n_pool + k, idx.to(tl.int64))
        dx = x - tl.load(base + idx * 3)
        dy = y - tl.load(base + idx * 3 + 1)
        dz = z - tl.load(base + idx * 3 + 2)
        dist = tl.minimum(dist, tl.sqrt_rn(sqdist(dx, dy, dz)))
        dist = tl.where(offs == idx, -1e10, dist)


@triton.jit
def _dist_kernel(xyz_ptr, p_ptr, out_ptr, N, BLOCK: tl.constexpr):
    """Debug: the kernel's distance of every point to p (for the bitwise check against torch)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < N
    dx = tl.load(xyz_ptr + offs * 3, mask=inb, other=0.0) - tl.load(p_ptr)
    dy = tl.load(xyz_ptr + offs * 3 + 1, mask=inb, other=0.0) - tl.load(p_ptr + 1)
    dz = tl.load(xyz_ptr + offs * 3 + 2, mask=inb, other=0.0) - tl.load(p_ptr + 2)
    tl.store(out_ptr + offs, tl.sqrt_rn(sqdist(dx, dy, dz)), mask=inb)


def masked_fps_triton(xyz: torch.Tensor, mask: torch.Tensor, n_pool: int) -> torch.Tensor:
    """Same contract as scene_encoder.masked_fps for CUDA fp32 xyz (B, N, 3) and bool mask (B, N)."""
    B, N, _ = xyz.shape
    out = torch.empty(B, n_pool, dtype=torch.long, device=xyz.device)
    block = max(1024, 1 << (N - 1).bit_length())
    _fps_kernel[(B,)](xyz.float().contiguous(), mask.to(torch.uint8).contiguous(),
                      mask.sum(dim=1, dtype=torch.int32), out, N, n_pool,
                      BLOCK=block, num_warps=min(32, block // 256),
                      enable_fp_fusion=False)
    return out


def point_dist(xyz: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Debug: (N, 3) points, (3,) p -> the kernel's distances (N,)."""
    N = xyz.shape[0]
    out = torch.empty(N, dtype=torch.float32, device=xyz.device)
    _dist_kernel[(triton.cdiv(N, 1024),)](xyz.contiguous(), p.contiguous(), out, N, BLOCK=1024,
                                          enable_fp_fusion=False)
    return out
