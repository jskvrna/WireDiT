"""Model inputs and sampling helpers shared by the Building3D tools."""
from __future__ import annotations

import numpy as np
import torch

from data.transforms import seeded_point_resample

SCENE_KEYS = ("scene_xyz", "scene_type_ids", "scene_gestalt_ids", "scene_gestalt_id2", "scene_gestalt_w1",
              "scene_ade_ids", "scene_geom_conf", "scene_sem_conf", "scene_rgb", "scene_nir",
              "scene_intensity", "bbox_center", "bbox_scale", "bbox_R")


def set_precision(precision: str) -> bool:
    """Configure matmul precision; returns whether to run in bf16. ``fp32`` disables TF32, so the
    computation is plain float32 throughout (the setting of the recorded Tallinn submission)."""
    if precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return False
    if precision == "bf16":
        return True
    raise ValueError(f"precision must be fp32 or bf16, got {precision!r}")


def scene_batch(record: dict, n_pts: int, device: torch.device) -> dict:
    """One building as a batch of size 1, resampled to ``n_pts`` points seeded by its id."""
    sample = seeded_point_resample(dict(record), n_pts)
    return {k: sample[k].unsqueeze(0).to(device) for k in SCENE_KEYS}


def yaw_matrices(n: int) -> torch.Tensor:
    """(n, 3, 3) float64 rotations about the Y (up) axis by 2*pi*k/n; member 0 is the identity."""
    theta = torch.arange(n, dtype=torch.float64) * (2.0 * np.pi / n)
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.zeros(n, 3, 3, dtype=torch.float64)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1.0, -s, c
    return R


def rotated_members(batch: dict, R: torch.Tensor) -> dict:
    """Replicate a size-1 batch once per rotation in ``R`` (M, 3, 3); only the points rotate
    (the other channels are per-point scalars or ids, and predictions are rotated back)."""
    m = R.shape[0]
    out = {k: v.expand(m, *v.shape[1:]).contiguous() for k, v in batch.items()}
    xyz = batch["scene_xyz"][0].double()
    out["scene_xyz"] = torch.einsum("mij,nj->mni", R.to(xyz.device), xyz).to(batch["scene_xyz"].dtype)
    return out
