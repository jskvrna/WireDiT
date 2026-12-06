"""Positional encodings shared across scene encoder and denoiser."""
import math
import torch


def fourier_3d(xyz: torch.Tensor, d_model: int) -> torch.Tensor:
    """High-frequency Fourier encoding for normalized 3D coordinates.

    The scene coordinates are normalized to roughly [-1, 1], so transformer-style
    1/10000 frequencies barely move. Powers of two give the model usable local
    detail while preserving the same output shape as the old encoding.
    """
    assert d_model % 6 == 0, f"d_model={d_model} must be divisible by 6"
    n_freq = d_model // 6
    i = torch.arange(n_freq, device=xyz.device, dtype=xyz.dtype)
    freqs = (2.0 ** i) * math.pi

    args = xyz.unsqueeze(-1) * freqs
    sincos = torch.stack([args.sin(), args.cos()], dim=-2)
    return sincos.flatten(-3)


def sinusoidal_3d(xyz: torch.Tensor, d_model: int) -> torch.Tensor:
    """Sinusoidal positional encoding for 3D points.

    Args:
        xyz: (..., 3) coordinates, ideally in ~[-1, 1]
        d_model: output dim, must be divisible by 6

    Returns: (..., d_model)
    """
    assert d_model % 6 == 0, f"d_model={d_model} must be divisible by 6"
    n_freq = d_model // 6  # per-axis: n_freq sin + n_freq cos
    i = torch.arange(n_freq, device=xyz.device, dtype=xyz.dtype)
    freqs = torch.pow(10000.0, -2.0 * i / (2 * n_freq))  # (n_freq,)

    args = xyz.unsqueeze(-1) * freqs                         # (..., 3, n_freq)
    sincos = torch.stack([args.sin(), args.cos()], dim=-2)   # (..., 3, 2, n_freq)
    return sincos.flatten(-3)                                # (..., 3*2*n_freq) = d_model
    # Ordering: [sin_x, cos_x, sin_y, cos_y, sin_z, cos_z], each of length n_freq —
    # matches the original Python-loop implementation for checkpoint compatibility.


def timestep_emb(t: torch.Tensor, d_model: int) -> torch.Tensor:
    """Sinusoidal timestep embedding.

    Args:
        t: (B,) float in [0, 1]
        d_model: must be even

    Returns: (B, d_model)
    """
    half = d_model // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=t.dtype) / half
    )
    args = t[:, None] * freqs[None]  # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
