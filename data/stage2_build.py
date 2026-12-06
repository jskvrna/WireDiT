"""Stage-2 scene builder: crop raw foreground points to the inflated convex hull
of the stage-1 predicted wireframe, attach per-point V10 semantics, and return
an oversampled world-coord point cloud the stage-2 dataloader can subsample +
augment + normalize on the fly.

This module is shared by:
  - the offline cache builder (``scripts/precompute_stage2_scenes.py``), which
    runs CPU-only across many tars in parallel;
  - the online stage-2 inference path, which calls ``build_stage2_scene`` for a
    single sample after running stage 1.

We deliberately keep ``scene_xyz`` in raw world coordinates here. The bbox
(center/scale) is recomputed PER AUGMENTED SAMPLE in the dataloader so that
random yaw + flip produce a tight, axis-aligned normalisation each epoch.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from data.preprocess import (
    _colmap_geom_conf,
    colmap_points_full,
    fit_depth_label_cache,
    nearest_colmap_rgb,
    project_semantics_to_colmap_points,
)


# Stage-2 cache stores all per-point arrays in raw world coordinates so that
# augmentation and bbox normalisation can happen in the dataloader.
STAGE2_POINT_KEYS = (
    "raw_xyz",
    "raw_type_ids",
    "raw_gestalt_ids",
    "raw_gestalt_id2",
    "raw_gestalt_w1",
    "raw_ade_ids",
    "raw_geom_conf",
    "raw_sem_conf",
    "raw_rgb",
)


def _asymmetric_support(normals: np.ndarray, above_m: float, below_m: float,
                        side_m: float) -> np.ndarray:
    nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
    return (
        side_m * (np.abs(nx) + np.abs(ny))
        + above_m * np.maximum(nz, 0.0)
        + below_m * np.maximum(-nz, 0.0)
    )


class HullFilter:
    """Inflated convex-hull half-space test. Same math as viz_pred_wireframe_slab.HullFilter."""

    __slots__ = ("normals_T", "offset_minus_h", "lo", "hi", "n_faces", "valid")

    def __init__(self, pred_verts: np.ndarray, above_m: float, below_m: float, side_m: float):
        self.normals_T = None
        self.offset_minus_h = None
        self.lo = np.full(3, np.nan, dtype=np.float32)
        self.hi = np.full(3, np.nan, dtype=np.float32)
        self.n_faces = 0
        self.valid = False

        if pred_verts is None or len(pred_verts) < 4:
            return
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(np.asarray(pred_verts, dtype=np.float64))
        except Exception:
            return

        eqs = np.asarray(hull.equations, dtype=np.float32)
        normals = eqs[:, :3]
        offsets = eqs[:, 3]
        h = _asymmetric_support(normals, above_m, below_m, side_m).astype(np.float32, copy=False)
        self.offset_minus_h = (h - offsets).astype(np.float32, copy=False)
        self.normals_T = np.ascontiguousarray(normals.T, dtype=np.float32)

        hull_verts = np.asarray(hull.points[hull.vertices], dtype=np.float32)
        lo = hull_verts.min(axis=0)
        hi = hull_verts.max(axis=0)
        margin = np.array([side_m, side_m, 0.0], dtype=np.float32)
        self.lo = lo - margin
        self.lo[2] -= float(below_m)
        self.hi = hi + margin
        self.hi[2] += float(above_m)
        self.n_faces = int(normals.shape[0])
        self.valid = True

    def mask(self, points: np.ndarray) -> np.ndarray:
        n = len(points)
        if not self.valid or n == 0:
            return np.zeros(n, dtype=bool)
        P = np.ascontiguousarray(points, dtype=np.float32)
        lo, hi = self.lo, self.hi
        aabb = (
            (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0])
            & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
            & (P[:, 2] >= lo[2]) & (P[:, 2] <= hi[2])
        )
        survivors = np.flatnonzero(aabb)
        if survivors.size == 0:
            return aabb
        sub = P[survivors]
        dots = sub @ self.normals_T
        inside_sub = (dots <= self.offset_minus_h[None, :]).all(axis=1)
        out = np.zeros(n, dtype=bool)
        out[survivors[inside_sub]] = True
        return out


# ---------------------------------------------------------------------------
# Per-provenance extractors (raw world coords + V10 semantics)
# ---------------------------------------------------------------------------

def _colmap_xyz_with_semantics(
    sample: dict,
    colmap_rec,
    hull: HullFilter,
    cache: Optional[dict] = None,
) -> dict:
    """All hull-kept COLMAP points with V10 per-point features.

    If ``cache`` (the ``["_cache"]["colmap"]`` block from
    :func:`build_scene_input` with ``return_cache=True``) is supplied, the
    expensive ``project_semantics_to_colmap_points`` call is skipped — we
    just index the precomputed per-point semantics by the hull mask.
    """
    if cache is not None:
        pids   = cache["pids"]
        xyz_all = cache["xyz"]
        tlen   = cache["track_len"]
        err    = cache["reproj_err"]
        rgb    = cache["rgb"]
        sem_all = cache["sem"]
    else:
        pids, xyz_all, tlen, err, rgb = colmap_points_full(colmap_rec)
        sem_all = None
    if len(xyz_all) == 0:
        return _empty_provenance(0, type_id=0)

    keep = hull.mask(xyz_all) if hull.valid else np.ones(len(xyz_all), dtype=bool)
    finite = np.isfinite(xyz_all).all(axis=1)
    keep &= finite
    if not keep.any():
        return _empty_provenance(0, type_id=0)

    sel = np.flatnonzero(keep)
    if sem_all is not None:
        sem = {
            "gestalt_id1":     sem_all["gestalt_id1"][sel],
            "gestalt_id2":     sem_all["gestalt_id2"][sel],
            "gestalt_w1":      sem_all["gestalt_w1"][sel],
            "ade_ids":         sem_all["ade_ids"][sel],
            "gest_top1_count": sem_all["gest_top1_count"][sel],
        }
    else:
        sem = project_semantics_to_colmap_points(sample, colmap_rec, sel, xyz_all[sel])
    return {
        "raw_xyz":         xyz_all[sel].astype(np.float32, copy=False),
        "raw_type_ids":    np.zeros(len(sel), dtype=np.int64),
        "raw_gestalt_ids": sem["gestalt_id1"].astype(np.int64, copy=False),
        "raw_gestalt_id2": sem["gestalt_id2"].astype(np.int64, copy=False),
        "raw_gestalt_w1":  sem["gestalt_w1"].astype(np.float32, copy=False),
        "raw_ade_ids":     sem["ade_ids"].astype(np.int64, copy=False),
        "raw_geom_conf":   _colmap_geom_conf(tlen[sel], err[sel]).astype(np.float32, copy=False),
        "raw_sem_conf":    np.clip(sem["gest_top1_count"] / 5.0, 0.0, 1.0).astype(np.float32),
        "raw_rgb":         rgb[sel].astype(np.uint8, copy=False),
    }


def _depth_xyz_with_semantics(
    sample: dict,
    colmap_rec,
    hull: HullFilter,
    n_per_image: int,
    rng: np.random.Generator,
    depth_cache: Optional[list[dict]] = None,
) -> dict:
    """All hull-kept depth-unprojected points with single-pixel V10 semantics.

    Mirrors ``unproject_depth_tiered`` but without the Tier-1/Tier-2 gestalt
    gate — the hull already restricts us to the region of interest, so we keep
    every valid-depth pixel and let stage 2 learn from the richer cloud.

    When ``depth_cache`` (from :func:`data.preprocess.fit_depth_label_cache`)
    is supplied, the per-image decode + depth fitting is skipped.

    ``raw_rgb`` (nearest-COLMAP colour) is NOT set here: it is a per-point
    function of ``raw_xyz``, so :func:`build_stage2_scene` looks it up only for
    the points that survive subsampling.
    """
    if depth_cache is None:
        depth_cache = fit_depth_label_cache(sample, colmap_rec)

    all_xyz, all_gids, all_g2, all_w1, all_ade, all_conf = [], [], [], [], [], []

    for entry in depth_cache:
        depth_fitted = entry["depth_fitted"]
        Ki = entry["Ki"]; Ri = entry["Ri"]; ti = entry["ti"]
        gest_ids = entry["gest_ids"]; ade_ids = entry["ade_ids"]
        fx, fy = float(Ki[0, 0]), float(Ki[1, 1])
        cx, cy = float(Ki[0, 2]), float(Ki[1, 2])

        H, W = depth_fitted.shape
        flat = np.flatnonzero(np.isfinite(depth_fitted) & (depth_fitted > 0.1))  # row-major == np.nonzero
        if flat.size == 0:
            continue

        # Cap per-image budget before the (still expensive) unproject + hull test.
        if n_per_image > 0 and flat.size > n_per_image:
            flat = flat[rng.choice(flat.size, n_per_image, replace=False)]
        ys, xs = np.divmod(flat, W)

        depths = depth_fitted.ravel()[flat].astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            x_cam = ((xs.astype(np.float32) - cx) / fx) * depths
            y_cam = ((ys.astype(np.float32) - cy) / fy) * depths
        pts_cam = np.stack([x_cam, y_cam, depths], axis=1)
        finite_cam = np.isfinite(pts_cam).all(axis=1)
        if not finite_cam.any():
            continue
        pts_cam = pts_cam[finite_cam]
        ys, xs = ys[finite_cam], xs[finite_cam]
        depths = depths[finite_cam]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            pts_world = (pts_cam - ti[None]) @ Ri
        finite_w = np.isfinite(pts_world).all(axis=1)
        if not finite_w.any():
            continue
        pts_world = pts_world[finite_w].astype(np.float32, copy=False)
        ys, xs = ys[finite_w], xs[finite_w]
        depths = depths[finite_w]

        in_hull = hull.mask(pts_world) if hull.valid else np.ones(len(pts_world), dtype=bool)
        if not in_hull.any():
            continue
        pts_world = pts_world[in_hull]
        ys, xs = ys[in_hull], xs[in_hull]
        depths = depths[in_hull]

        # Per-pixel single-sample gestalt + ADE IDs (-1 without a gestalt image).
        if gest_ids is not None:
            gids = gest_ids[ys, xs].astype(np.int64)
        else:
            gids = np.full(len(ys), -1, dtype=np.int64)
        aids = ade_ids[ys, xs].astype(np.int64)

        conf = np.clip(2.0 / np.maximum(depths, 0.5), 0.0, 1.0).astype(np.float32)
        all_xyz.append(pts_world)
        all_gids.append(gids)
        all_g2.append(np.full(len(ys), -1, dtype=np.int64))
        all_w1.append(np.ones(len(ys), dtype=np.float32))
        all_ade.append(aids)
        all_conf.append(conf)

    if not all_xyz:
        return _empty_provenance(0, type_id=1)

    xyz = np.concatenate(all_xyz, axis=0)
    gids = np.concatenate(all_gids, axis=0)
    g2 = np.concatenate(all_g2, axis=0)
    w1 = np.concatenate(all_w1, axis=0)
    ade = np.concatenate(all_ade, axis=0)
    conf = np.concatenate(all_conf, axis=0)

    return {
        "raw_xyz":         xyz.astype(np.float32, copy=False),
        "raw_type_ids":    np.full(len(xyz), 1, dtype=np.int64),
        "raw_gestalt_ids": gids,
        "raw_gestalt_id2": g2,
        "raw_gestalt_w1":  w1,
        "raw_ade_ids":     ade,
        "raw_geom_conf":   conf,
        "raw_sem_conf":    np.ones(len(xyz), dtype=np.float32),
    }


def _empty_provenance(n: int, type_id: int) -> dict:
    return {
        "raw_xyz":         np.zeros((n, 3), dtype=np.float32),
        "raw_type_ids":    np.full(n, type_id, dtype=np.int64),
        "raw_gestalt_ids": np.full(n, -1, dtype=np.int64),
        "raw_gestalt_id2": np.full(n, -1, dtype=np.int64),
        "raw_gestalt_w1":  np.ones(n, dtype=np.float32),
        "raw_ade_ids":     np.zeros(n, dtype=np.int64),
        "raw_geom_conf":   np.zeros(n, dtype=np.float32),
        "raw_sem_conf":    np.zeros(n, dtype=np.float32),
        "raw_rgb":         np.zeros((n, 3), dtype=np.uint8),
    }


def _subsample(arrs: dict, target_n: int, rng: np.random.Generator) -> dict:
    """Randomly subsample co-permuted per-point arrays to ``target_n`` rows.
    Pads by random-replacement if fewer points are available."""
    n = len(arrs["raw_xyz"])
    if target_n <= 0:
        return {k: v[:0] for k, v in arrs.items()}
    if n == 0:
        return _empty_provenance(target_n, type_id=int(arrs["raw_type_ids"][0]) if len(arrs["raw_type_ids"]) else 0)
    if n == target_n:
        return arrs
    if n > target_n:
        idx = rng.choice(n, target_n, replace=False)
    else:
        pad = rng.choice(n, target_n - n, replace=True)
        idx = np.concatenate([np.arange(n), pad])
    return {k: v[idx] for k, v in arrs.items()}


def _concat_provenances(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]], axis=0) for k in STAGE2_POINT_KEYS}


def build_stage2_scene(
    raw_sample: dict,
    colmap_rec,
    pred_verts: np.ndarray,
    pred_edges: np.ndarray,
    above_m: float = 0.5,
    below_m: float = 0.5,
    side_m: float = 0.5,
    n_col_oversample: int = 10_000,
    n_dep_oversample: int = 10_000,
    n_depth_per_image_cap: int = 30_000,
    rng: Optional[np.random.Generator] = None,
    cache: Optional[dict] = None,
) -> dict:
    """Produce a stage-2 cache row in RAW WORLD COORDS.

    Returns a dict with all keys in ``STAGE2_POINT_KEYS`` (each (N, ...))
    plus ``stage1_verts_world`` (M, 3), ``stage1_edges`` (E, 2), and counts.
    The dataloader is responsible for random subsample to 8k+8k, augmentation,
    bbox recompute, and normalisation.

    ``cache`` is the optional ``["_cache"]`` block from
    :func:`data.preprocess.build_scene_input` (with ``return_cache=True``).
    When supplied, the COLMAP semantic projection, KD-tree and per-image depth
    fitting that stage 1 already performed are reused instead of repeated, and
    ``colmap_rec`` is not used.
    """
    if rng is None:
        rng = np.random.default_rng()

    colmap_cache = cache["colmap"] if cache is not None else None
    depth_cache  = cache["depth"]  if cache is not None else None
    if colmap_cache is not None:
        colmap_xyz, colmap_rgb, colmap_kd = colmap_cache["xyz"], colmap_cache["rgb"], colmap_cache["kdtree"]
    else:
        _, colmap_xyz, _, _, colmap_rgb = colmap_points_full(colmap_rec)
        colmap_kd = None

    hull = HullFilter(pred_verts, above_m, below_m, side_m)

    col = _colmap_xyz_with_semantics(raw_sample, colmap_rec, hull, cache=colmap_cache)
    dep = _depth_xyz_with_semantics(
        raw_sample, colmap_rec, hull,
        n_per_image=n_depth_per_image_cap, rng=rng,
        depth_cache=depth_cache,
    )

    col = _subsample(col, n_col_oversample, rng)
    dep = _subsample(dep, n_dep_oversample, rng)
    if "raw_rgb" not in dep:  # absent unless an empty provenance was padded with zeros
        # Depth points have no native RGB; inherit from the nearest COLMAP neighbour.
        dep["raw_rgb"] = nearest_colmap_rgb(dep["raw_xyz"], colmap_xyz, colmap_rgb, tree=colmap_kd)
    pts = _concat_provenances(col, dep)

    return {
        **pts,
        "n_colmap": int(n_col_oversample),
        "n_depth":  int(n_dep_oversample),
        "stage1_verts_world": np.asarray(pred_verts, dtype=np.float32).reshape(-1, 3),
        "stage1_edges":       np.asarray(pred_edges, dtype=np.int64).reshape(-1, 2),
        "hull_valid": bool(hull.valid),
    }
