"""Building3D roofs as S23DR-style model inputs, and the training cache builder.

Raw layout of a Building3D subset (e.g. Tallinn)::

    {root}/{split}/xyz/{id}.xyz          # x y z r g b nir intensity, Z-up metres (UTM)
    {root}/{split}/wireframe/{id}.obj    # 'v x y z' vertices, 'l i j' 1-based edges

The model works in a Y-up frame, so points and vertices are rotated by ``Z_UP_TO_Y_UP``
((x, y, z) -> (x, z, -y), a proper rotation). Each building is normalised like a HoHo scene:
median centre, 95th-percentile radius. There are no semantic labels or cameras; the semantic
channels carry the encoder's "unobserved" sentinels and NIR / intensity go to its LiDAR branch.
Records keep every point (cache version ``b3d_v2``); the resample to the model's ``n_pts`` happens
in ``data.transforms`` (random per epoch for training, seeded by the building id for evaluation).

The official test split ships ``xyz/`` only. A deterministic hash of the building id carves a
held-out ``{split}_val`` split out of train (``--val_frac``).

    uv run python -m building3d.data --root datasets/building3d/extracted/Tallinn \\
        --out_dir datasets/building3d/cache_Tallinn --split train --k_verts 64 --val_frac 0.1 --val_seed 0
"""
from __future__ import annotations

import argparse
import logging
import pickle
import zlib
from pathlib import Path

import numpy as np
import torch

from data.dataset import SHARD_FILENAME_TEMPLATE

logger = logging.getLogger(__name__)

CACHE_VERSION = "b3d_v2"
# Z-up (Building3D) -> Y-up (model). det = +1.
Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0],
                         [0.0, -1.0, 0.0]])


class EmptyWireframe(ValueError):
    """A ground-truth OBJ without vertices; such buildings are left out of caches and evaluation."""


def load_xyz(path: str | Path) -> np.ndarray:
    """(N, 8) float64: xyz, rgb, NIR, intensity. NIR is clipped to [0, 255] and intensity to
    [0, 1]; a few release files store intensity as raw uint16, which is rescaled by 1/65535."""
    pc = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if pc.shape[1] != 8:
        raise ValueError(f"{path}: expected 8 columns (x y z r g b nir intensity), got {pc.shape[1]}")
    if len(pc) == 0:
        raise ValueError(f"{path}: empty point cloud")
    if pc[:, 7].max() > 1.0:
        logger.warning("%s: intensity max %.0f > 1, rescaling by 1/65535 (raw uint16)", path, pc[:, 7].max())
        pc[:, 7] /= 65535.0
    pc[:, 6] = np.clip(pc[:, 6], 0.0, 255.0)
    pc[:, 7] = np.clip(pc[:, 7], 0.0, 1.0)
    return pc


def load_wireframe(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """OBJ wireframe -> (vertices (V, 3) float64, edges (E, 2) int64): 0-based, each edge sorted
    (i < j), duplicates removed, rows in lexicographic order."""
    verts, edges = [], []
    for tok in (line.split() for line in Path(path).read_text().splitlines()):
        if tok and tok[0] == "v":
            verts.append(tok[1:4])
        elif tok and tok[0] == "l":
            edges.append(tok[1:3])
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    e = np.sort(np.asarray(edges, dtype=np.int64).reshape(-1, 2) - 1, axis=1)
    return v, np.unique(e, axis=0).reshape(-1, 2)


def write_wireframe(path: str | Path, verts: np.ndarray, edges: np.ndarray) -> None:
    """Write the OBJ wireframe format of the Building3D submissions: one ``v x y z`` line per
    vertex (full float64 precision), then one ``l i j`` line per edge with 1-based indices."""
    lines = [f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in np.asarray(verts, dtype=np.float64)]
    lines += [f"l {i} {j}" for i, j in np.asarray(edges, dtype=np.int64) + 1]
    Path(path).write_text("\n".join(lines) + "\n")


def drop_isolated(verts: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep only vertices used by an edge, re-indexing the edges."""
    used, inverse = np.unique(edges, return_inverse=True)
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3)[used], inverse.reshape(-1, 2)


def read_building(xyz_path: Path, obj_path: Path | None, k_verts: int) -> tuple[dict, np.ndarray]:
    """(record, all points in the Y-up frame (N, 3) float64). ``obj_path=None`` (test split) gives
    a record without ground truth (``n_gt_verts`` 0, all slots padding)."""
    pc = load_xyz(xyz_path)
    pts = pc[:, :3] @ Z_UP_TO_Y_UP.T
    if obj_path is None:
        gt_v, gt_e = np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64)
    else:
        gt_v, gt_e = load_wireframe(obj_path)
        if len(gt_v) == 0:
            raise EmptyWireframe(obj_path.stem)
        gt_v = gt_v @ Z_UP_TO_Y_UP.T
    # The centre is rounded to float32 once and used for both normalisation and de-normalisation,
    # so the round trip is exact in float64.
    center = np.median(pts, axis=0).astype(np.float32)
    scale = float(max(np.percentile(np.linalg.norm(pts - center, axis=1), 95.0), 1e-3))
    if len(gt_v) > k_verts:
        logger.warning("%s: %d GT vertices > k_verts=%d, truncating", xyz_path.stem, len(gt_v), k_verts)
    n_real = min(len(gt_v), k_verts)
    verts_gt = np.zeros((k_verts, 4), dtype=np.float32)
    verts_gt[:n_real, :3] = (gt_v[:n_real] - center) / scale
    verts_gt[:, 3] = np.where(np.arange(k_verts) < n_real, 1.0, -1.0)
    n = len(pts)
    record = {
        "scene_xyz": torch.from_numpy(((pts - center) / scale).astype(np.float32)),
        "scene_type_ids": torch.zeros(n, dtype=torch.int64),            # measured 3D point
        "scene_gestalt_ids": torch.full((n,), -1, dtype=torch.int64),   # unobserved sentinel
        "scene_gestalt_id2": torch.full((n,), -1, dtype=torch.int64),
        "scene_gestalt_w1": torch.zeros(n, dtype=torch.float32),
        "scene_ade_ids": torch.zeros(n, dtype=torch.int64),             # unknown
        "scene_geom_conf": torch.ones(n, dtype=torch.float32),
        "scene_sem_conf": torch.zeros(n, dtype=torch.float32),
        "scene_rgb": torch.from_numpy(pc[:, 3:6].astype(np.uint8)),
        "scene_nir": torch.from_numpy(pc[:, 6].astype(np.float32)),
        "scene_intensity": torch.from_numpy(pc[:, 7].astype(np.float32)),
        "verts_gt": torch.from_numpy(verts_gt),
        "bbox_center": torch.from_numpy(center),
        "bbox_scale": torch.tensor(scale, dtype=torch.float32),
        "bbox_R": torch.eye(3),
        "order_id": xyz_path.stem,
        "n_gt_verts": int(len(gt_v)),
        # float64: UTM-magnitude metres, where a float32 ulp is 0.5 m.
        "wf_vertices_raw": gt_v.astype(np.float64),
        "wf_edges_raw": gt_e,
    }
    return record, pts


def list_split(root: Path, split: str, with_gt: bool) -> list[tuple[Path, Path | None]]:
    """Sorted (xyz, wireframe) pairs of a raw split. ``with_gt=False`` pairs every building with
    None (the test split has no wireframes); with ``with_gt`` buildings without a wireframe file
    are left out and counted."""
    xyz = sorted((root / split / "xyz").glob("*.xyz"))
    if not xyz:
        raise FileNotFoundError(f"no .xyz files under {root / split / 'xyz'}")
    if not with_gt:
        return [(x, None) for x in xyz]
    pairs = [(x, root / split / "wireframe" / f"{x.stem}.obj") for x in xyz]
    kept = [(x, o) for x, o in pairs if o.exists()]
    if len(kept) < len(pairs):
        print(f"[b3d] {split}: {len(pairs) - len(kept)} of {len(pairs)} buildings have no wireframe file, "
              f"left out", flush=True)
    return kept


def is_val(order_id: str, val_frac: float, val_seed: int) -> bool:
    """Deterministic held-out assignment, independent of file order and sharding."""
    return zlib.crc32(f"{val_seed}:{order_id}".encode()) % 10_000 < val_frac * 10_000


def val_pairs(root: Path, val_frac: float, val_seed: int) -> list[tuple[Path, Path]]:
    """The held-out ``train_val`` buildings of the raw train split."""
    return [p for p in list_split(root, "train", with_gt=True) if is_val(p[0].stem, val_frac, val_seed)]


def write_shards(pairs: list, out_dir: Path, split_name: str, k_verts: int, shard_size: int,
                 shard_index: int, total_shards: int) -> None:
    """Featurise ``pairs`` into ``{split_name}.b3d_v2.shard{NNN}-of-{TTT}.pkl`` (+ ``.count``);
    shards are assigned round-robin to ``total_shards`` tasks; existing shards are kept."""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = [pairs[i:i + shard_size] for i in range(0, len(pairs), shard_size)]
    for si in range(shard_index, len(groups), total_shards):
        path = out_dir / SHARD_FILENAME_TEMPLATE.format(split=split_name, ver=CACHE_VERSION,
                                                        shard=si, total=len(groups))
        if path.exists():
            print(f"[b3d] exists, kept: {path.name}", flush=True)
            continue
        rows, empty = [], 0
        for x, o in groups[si]:
            try:
                rows.append(read_building(x, o, k_verts)[0])
            except EmptyWireframe:
                empty += 1
        if empty:
            print(f"[b3d] {path.name}: {empty} buildings with an empty wireframe left out", flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(rows))
        tmp.replace(path)
        path.with_suffix(path.suffix + ".count").write_text(str(len(rows)))
        print(f"[b3d] wrote {path.name} ({len(rows)} buildings)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build Building3D cache shards (cache version b3d_v2)")
    p.add_argument("--root", required=True, type=Path, help="Subset root holding train/ and test/")
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["train", "test"])
    p.add_argument("--k_verts", required=True, type=int, help="Vertex slots; must match the model")
    p.add_argument("--val_frac", type=float, default=0.0,
                   help="train only: fraction carved into '{split}_val' (0 = no carve)")
    p.add_argument("--val_seed", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=2000)
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--total_shards", type=int, default=1)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    pairs = list_split(args.root, args.split, with_gt=args.split == "train")
    if args.val_frac > 0.0:
        if args.split != "train":
            raise SystemExit("--val_frac applies to the train split only")
        held = [is_val(x.stem, args.val_frac, args.val_seed) for x, _ in pairs]
        write_shards([q for q, h in zip(pairs, held) if h], args.out_dir, f"{args.split}_val", args.k_verts,
                     args.shard_size, args.shard_index, args.total_shards)
        pairs = [q for q, h in zip(pairs, held) if not h]
    write_shards(pairs, args.out_dir, args.split, args.k_verts, args.shard_size, args.shard_index,
                 args.total_shards)


if __name__ == "__main__":
    main()
