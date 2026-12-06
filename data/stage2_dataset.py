"""Stage-2 in-memory cache dataset.

Each cache row holds an OVERSAMPLED raw-world-coords point cloud (~10k COLMAP +
~10k depth) with per-point V10 semantics, plus the stage-1 predicted wireframe.
The dataloader's ``__getitem__`` does, per epoch / per sample:

  1. Random subsample per provenance to ``n_pts // 2 + n_pts // 2`` (default
     16k = 8k + 8k).
  2. Apply random yaw rotation (Y axis) + random ±X flip in WORLD coords.
     Same transform is applied to the stage-1 init verts and GT verts.
  3. Recompute bbox (median centre + P95 scale) from the post-augmentation
     scene points.
  4. Normalise scene_xyz, init_verts, and GT verts into the bbox frame.
  5. Pad GT verts to (K, 4) with validity flags; pad init_verts to (K, 3) with
     a (K,) valid mask.
  6. Apply per-point XYZ jitter in normalised coords.

Eval mode (``augment=False``) skips rotation/flip/jitter and uses a deterministic
prefix slice instead of random subsampling.

Shard filename: ``{split}.stage2.shard{NNN}-of-{TOTAL}.pkl``
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from data.dataset import _split_aliases
from data.stage2_build import STAGE2_POINT_KEYS

STAGE2_SHARD_GLOB_PATTERN = "{split}.stage2{variant_glob}.shard*.pkl"
STAGE2_SHARD_FILENAME = "{split}.stage2{variant_part}.shard{shard:03d}-of-{total:03d}.pkl"
# Matches either {split}.stage2.shard{NNN}-of-{TOTAL}.pkl  (v1)
# or         {split}.stage2.{variant}.shard{NNN}-of-{TOTAL}.pkl  (e.g. v2)
_STAGE2_SHARD_RE = re.compile(
    r"\.stage2(?:\.(?P<variant>[A-Za-z0-9_]+))?\.shard(?P<idx>\d{3})-of-(?P<tot>\d{3})\.pkl$"
)


def stage2_shard_filename(
    split: str,
    shard_idx: int,
    total: int,
    variant: Optional[str] = None,
) -> str:
    """v1 (variant=None) → ``{split}.stage2.shard{NNN}-of-{TOTAL}.pkl``.
    v2 (variant="v2") → ``{split}.stage2.v2.shard{NNN}-of-{TOTAL}.pkl``.
    """
    variant_part = f".{variant}" if variant else ""
    return STAGE2_SHARD_FILENAME.format(
        split=_split_aliases(split), variant_part=variant_part,
        shard=shard_idx, total=total,
    )


def discover_stage2_shards(
    cache_dir: Path,
    split: str,
    variant: Optional[str] = None,
) -> list[Path]:
    """List stage-2 shards of the given variant.

    ``variant=None`` (default) selects the v1 files, which have *no* variant
    infix. ``variant="v2"`` selects the v2 files. Variants coexist in the
    same directory.
    """
    split = _split_aliases(split)
    variant_glob = f".{variant}" if variant else ""
    # When variant is None we must exclude v2 files (which have an extra
    # infix); the glob alone would also match e.g. `.v2.shard*` because the
    # wildcard spans dots. So we filter via the regex below.
    candidates = list(Path(cache_dir).glob(
        STAGE2_SHARD_GLOB_PATTERN.format(split=split, variant_glob=variant_glob)
    ))
    out: list[tuple[int, Path]] = []
    for p in candidates:
        m = _STAGE2_SHARD_RE.search(p.name)
        if m is None:
            continue
        v = m.group("variant")  # None when no infix
        if (v or None) != (variant or None):
            continue
        out.append((int(m.group("idx")), p))
    out.sort(key=lambda iv: iv[0])
    return [p for _, p in out]


# ---------------------------------------------------------------------------
# Sample-level transform: world-coords → model-ready normalised batch entry
# ---------------------------------------------------------------------------

def _yaw_R(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float32)


def _robust_norm_params(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Median centre + P95 scale, mirroring data.preprocess._robust_norm_params."""
    pts = xyz.astype(np.float64, copy=False)
    center = np.median(pts, axis=0).astype(np.float32)
    d = np.linalg.norm(pts - center, axis=1)
    scale = float(max(np.percentile(d, 95.0), 1e-3))
    return center, scale


def _subsample_provenance(
    arrs: dict[str, np.ndarray],
    type_id: int,
    target_n: int,
    rng: np.random.Generator,
    augment: bool,
) -> dict[str, np.ndarray]:
    mask = arrs["raw_type_ids"] == type_id
    idx = np.flatnonzero(mask)
    n_avail = idx.size
    if n_avail == 0:
        # Pad with zeros — keeps batch shapes uniform when a provenance is missing.
        from data.stage2_build import _empty_provenance
        return _empty_provenance(target_n, type_id=type_id)
    if augment:
        if n_avail >= target_n:
            pick = rng.choice(n_avail, target_n, replace=False)
        else:
            pad = rng.choice(n_avail, target_n - n_avail, replace=True)
            pick = np.concatenate([np.arange(n_avail), pad])
    else:
        if n_avail >= target_n:
            pick = np.arange(target_n)
        else:
            tail = np.full(target_n - n_avail, n_avail - 1, dtype=np.int64)
            pick = np.concatenate([np.arange(n_avail), tail])
    sel = idx[pick]
    return {k: arrs[k][sel] for k in STAGE2_POINT_KEYS}


def _pad_init_verts(
    verts_norm: np.ndarray,
    k_verts: int,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad/clip stage-1 normalised verts to (K, 3) + return (K,) valid mask."""
    out = np.zeros((k_verts, 3), dtype=np.float32)
    valid = np.zeros(k_verts, dtype=bool)
    m = min(len(verts_norm), k_verts)
    if m > 0:
        # If there are more stage-1 verts than slots, take the first K. Slot
        # ordering is irrelevant downstream (Hungarian matching).
        out[:m] = verts_norm[:m].astype(np.float32, copy=False)
        valid[:m] = True
    return out, valid


def _build_gt_verts(
    verts_world: np.ndarray,
    keep_mask: Optional[np.ndarray],
    center: np.ndarray,
    scale: float,
    R_aug: np.ndarray,
    flip_x: bool,
    k_verts: int,
) -> np.ndarray:
    """Augment + normalise + pad GT verts to (K, 4) with the validity flag."""
    out = np.zeros((k_verts, 4), dtype=np.float32)
    out[:, 3] = -1.0
    if verts_world is None or len(verts_world) == 0:
        return out
    v = np.asarray(verts_world, dtype=np.float32).reshape(-1, 3)
    if keep_mask is not None:
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if len(keep_mask) == len(v):
            v = v[keep_mask]
    if len(v) == 0:
        return out
    if flip_x:
        v = v * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    v = v @ R_aug.T
    vn = ((v - center) / scale).astype(np.float32)
    n = min(len(vn), k_verts)
    out[:n, :3] = vn[:n]
    out[:n, 3] = 1.0
    return out


def stage2_row_to_sample(
    row: dict,
    n_pts: int,
    k_verts: int,
    augment: bool,
    flip: bool,
    yaw: bool,
    jitter_sigma: float,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Convert ONE stage-2 cache row into the model-ready dict.

    Designed to be called from both ``Stage2CachedDataset.__getitem__`` (offline
    cache → training) and the online inference path (after ``build_stage2_scene``
    fabricates the row from raw inputs + stage-1 prediction).
    """
    if rng is None:
        rng = np.random.default_rng()

    n_col = n_pts // 2
    n_dep = n_pts - n_col
    col = _subsample_provenance(row, 0, n_col, rng, augment)
    dep = _subsample_provenance(row, 1, n_dep, rng, augment)
    pts = {k: np.concatenate([col[k], dep[k]], axis=0) for k in STAGE2_POINT_KEYS}

    # --- Augmentation: yaw rotation + ±X flip in world coords ----------------
    R_aug = np.eye(3, dtype=np.float32)
    flip_x = False
    if augment:
        if yaw:
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            R_aug = _yaw_R(theta)
        if flip and rng.random() < 0.5:
            flip_x = True

    xyz_world = pts["raw_xyz"].astype(np.float32, copy=False)
    if flip_x:
        xyz_world = xyz_world * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
    xyz_world = xyz_world @ R_aug.T

    # --- Init verts (world coords after flip/yaw aug) ------------------------
    init_world = np.asarray(row.get("stage1_verts_world", np.zeros((0, 3))),
                            dtype=np.float32).reshape(-1, 3)
    if len(init_world) > 0:
        if flip_x:
            init_world = init_world * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
        init_world = init_world @ R_aug.T

    bbox_R = np.eye(3, dtype=np.float32)

    # Bbox normalisation
    center, scale = _robust_norm_params(xyz_world)
    scene_xyz_norm = ((xyz_world - center) / scale).astype(np.float32)

    # Init verts normalized (pad to k_verts)
    if len(init_world) > 0:
        init_norm = ((init_world - center) / scale).astype(np.float32)
    else:
        init_norm = np.zeros((0, 3), dtype=np.float32)
    init_padded, init_valid = _pad_init_verts(init_norm, k_verts, rng=rng)

    # GT verts normalized + padded to (k_verts, 4)
    verts_gt = _build_gt_verts(
        verts_world=row.get("wf_vertices_raw"),
        keep_mask=row.get("wf_vertex_kept_mask"),
        center=center, scale=scale, R_aug=R_aug, flip_x=flip_x,
        k_verts=k_verts,
    )

    # Jitter on scene only (verts_gt stays clean).
    if augment and jitter_sigma > 0.0:
        scene_xyz_norm = scene_xyz_norm + rng.normal(
            0.0, jitter_sigma, size=scene_xyz_norm.shape
        ).astype(np.float32)

    return {
        "scene_xyz":         torch.from_numpy(scene_xyz_norm),
        "scene_type_ids":    torch.from_numpy(pts["raw_type_ids"].astype(np.int64)),
        "scene_gestalt_ids": torch.from_numpy(pts["raw_gestalt_ids"].astype(np.int64)),
        "scene_gestalt_id2": torch.from_numpy(pts["raw_gestalt_id2"].astype(np.int64)),
        "scene_gestalt_w1":  torch.from_numpy(pts["raw_gestalt_w1"].astype(np.float32)),
        "scene_ade_ids":     torch.from_numpy(pts["raw_ade_ids"].astype(np.int64)),
        "scene_geom_conf":   torch.from_numpy(pts["raw_geom_conf"].astype(np.float32)),
        "scene_sem_conf":    torch.from_numpy(pts["raw_sem_conf"].astype(np.float32)),
        "scene_rgb":         torch.from_numpy(pts["raw_rgb"].astype(np.uint8)),
        "verts_gt":          torch.from_numpy(verts_gt),
        "init_verts":        torch.from_numpy(init_padded),
        "init_verts_valid":  torch.from_numpy(init_valid),
        "bbox_center":       torch.from_numpy(center.astype(np.float32)),
        "bbox_scale":        torch.tensor(scale, dtype=torch.float32),
        "bbox_R":            torch.from_numpy(bbox_R.astype(np.float32)),
        "order_id":          str(row.get("order_id", "")),
        "n_gt_verts":        int((verts_gt[:, 3] > 0).sum()),
        "wf_vertices_raw":   row.get("wf_vertices_raw"),
        "wf_edges_raw":      row.get("wf_edges_raw"),
        "wf_vertex_kept_mask": row.get("wf_vertex_kept_mask"),
        "wf_edge_kept_mask":   row.get("wf_edge_kept_mask"),
    }


# ---------------------------------------------------------------------------
# Map-style dataset
# ---------------------------------------------------------------------------

class Stage2CachedDataset(Dataset):
    """In-memory map-style dataset over stage-2 shards.

    Args:
        cache_dir: directory containing ``{split}.stage2.shard*.pkl`` files.
        split: ``train`` / ``validation``.
        n_pts: total scene points fed to the encoder per sample (default 16k),
            the in-loader subsample target.
        k_verts: matches stage-1's k_verts (typically 64).
        augment / flip / yaw / jitter_sigma: training-time transforms.
        n_samples: optional cap for debug runs.
        variant: shard filename infix to load. ``None`` (default) selects v1
            shards (``{split}.stage2.shard*.pkl``). ``"v2"`` selects v2
            shards (``{split}.stage2.v2.shard*.pkl``).
    """

    def __init__(
        self,
        cache_dir: str,
        split: str = "train",
        n_pts: int = 16_384,
        k_verts: int = 64,
        augment: bool = False,
        flip: bool = True,
        yaw: bool = True,
        jitter_sigma: float = 0.0,
        n_samples: Optional[int] = None,
        variant: Optional[str] = None,
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.split = _split_aliases(split)
        self.n_pts = int(n_pts)
        self.k_verts = int(k_verts)
        self.augment = bool(augment)
        self.flip = bool(flip)
        self.yaw = bool(yaw)
        self.jitter_sigma = float(jitter_sigma)
        self.variant = variant

        shard_paths = discover_stage2_shards(self.cache_dir, self.split, variant=variant)
        if not shard_paths:
            raise FileNotFoundError(
                f"No stage-2 cache shards found at {self.cache_dir} for split "
                f"{self.split} (variant={variant!r}).\n"
                f"Run scripts/precompute_stage2_scenes.py first."
            )

        self.samples: list[dict] = []
        n_dropped_hull = 0
        for p in shard_paths:
            with open(p, "rb") as f:
                rows = pickle.load(f)
            for r in rows:
                # Safety net for stale caches built before the precompute fix:
                # rows with a degenerate stage-1 hull are all-zero scenes and
                # contribute only noise to training.
                if not r.get("hull_valid", True):
                    n_dropped_hull += 1
                    continue
                self.samples.append(r)
        if n_dropped_hull:
            print(f"[stage2/dataset] dropped {n_dropped_hull} rows with hull_valid=False",
                  flush=True)
        if n_samples is not None:
            self.samples = self.samples[: n_samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        row = self.samples[idx]
        # Per-call RNG so DataLoader workers see different streams.
        rng = np.random.default_rng()
        return stage2_row_to_sample(
            row,
            n_pts=self.n_pts,
            k_verts=self.k_verts,
            augment=self.augment,
            flip=self.flip,
            yaw=self.yaw,
            jitter_sigma=self.jitter_sigma,
            rng=rng,
        )


def stage2_collate_fn(batch: list[dict]) -> dict:
    """Stack fixed-shape fields; keep ragged / string fields as lists."""
    base_keys = (
        "scene_xyz", "scene_type_ids",
        "scene_gestalt_ids", "scene_gestalt_id2", "scene_gestalt_w1",
        "scene_ade_ids", "scene_geom_conf", "scene_sem_conf",
        "scene_rgb",
        "verts_gt", "init_verts", "init_verts_valid",
        "bbox_center", "bbox_scale", "bbox_R",
    )
    out = {k: torch.stack([b[k] for b in batch]) for k in base_keys}
    out["order_id"] = [b["order_id"] for b in batch]
    out["n_gt_verts"] = [b["n_gt_verts"] for b in batch]
    out["wf_vertices_raw"] = [b.get("wf_vertices_raw") for b in batch]
    out["wf_edges_raw"] = [b.get("wf_edges_raw") for b in batch]
    out["wf_vertex_kept_mask"] = [b.get("wf_vertex_kept_mask") for b in batch]
    out["wf_edge_kept_mask"] = [b.get("wf_edge_kept_mask") for b in batch]
    return out
