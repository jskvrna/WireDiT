"""Sample every building under M yaw rotations and save the un-fused members.

Member m sees the building rotated about the vertical axis by 2*pi*m/M (the augmentation the model
was trained with); its prediction is rotated back, so all members share one frame. The M members of
a building are one batch (``--micro_batch`` splits it). Fusion runs afterwards on CPU
(``building3d.export_submission`` for the test split, ``building3d.score_dump`` for ``train_val``),
so one dump serves any number of fusion settings. Each building is seeded with ``--seed + i``.

Output: ``{out_dir}/{building id}.npz`` with ``verts_norm`` (M, K, 3) float32 in the canonical frame,
``valid_logit`` (M, K) and ``edge_logit`` (M, K, K) float16, the de-normalisation ``bbox_center``,
``bbox_scale``, ``bbox_R`` and the roof frame ``centroid`` / ``max_distance`` of the metric.

Recorded settings of the Tallinn test submission:

    uv run python -m building3d.tta_dump --ckpt building3d_tallinn.pth \\
        --raw_root datasets/building3d/extracted/Tallinn --split test \\
        --n_yaw 64 --n_sample_steps 20 --precision fp32 --seed 0 --out_dir dumps/tallinn_test_m64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from building3d.data import EmptyWireframe, list_split, read_building, val_pairs
from building3d.metrics import roof_frame
from building3d.model import rotated_members, scene_batch, set_precision, yaw_matrices
from models.build import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--raw_root", required=True, type=Path, help="Subset root holding train/ and test/")
    p.add_argument("--split", required=True, choices=["test", "train_val"])
    p.add_argument("--val_frac", type=float, help="train_val only: the carve used in training")
    p.add_argument("--val_seed", type=int, help="train_val only: the carve used in training")
    p.add_argument("--n_yaw", required=True, type=int, help="Members M")
    p.add_argument("--n_sample_steps", required=True, type=int)
    p.add_argument("--precision", required=True, choices=["fp32", "bf16"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--micro_batch", type=int, default=0, help="Members per forward pass (0 = all M at once)")
    p.add_argument("--shard", type=int, default=0, help="Process buildings i with i %% n_shards == shard")
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="Only the first N buildings (0 = all)")
    p.add_argument("--skip_existing", action="store_true", help="Skip buildings whose dump exists")
    args = p.parse_args()
    if (args.split == "train_val") != (args.val_frac is not None and args.val_seed is not None):
        p.error("--val_frac and --val_seed are required with --split train_val and only then")
    return args


def main() -> None:
    cli = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = set_precision(cli.precision)
    model, args = load_checkpoint(cli.ckpt, device)
    pairs = (list_split(cli.raw_root, "test", with_gt=False) if cli.split == "test"
             else val_pairs(cli.raw_root, cli.val_frac, cli.val_seed))
    if cli.limit > 0:
        pairs = pairs[:cli.limit]
    R = yaw_matrices(cli.n_yaw).to(device)
    chunk = cli.micro_batch if cli.micro_batch > 0 else cli.n_yaw
    cli.out_dir.mkdir(parents=True, exist_ok=True)

    n_done = 0
    for i in range(cli.shard, len(pairs), cli.n_shards):
        xyz_path, obj_path = pairs[i]
        out_path = cli.out_dir / f"{xyz_path.stem}.npz"
        if cli.skip_existing and out_path.exists():
            continue
        try:
            record, pts = read_building(xyz_path, obj_path, args["k_verts"])
        except EmptyWireframe:  # train_val only; left out of the training caches too
            continue
        torch.manual_seed(cli.seed + i)
        members = rotated_members(scene_batch(record, args["n_pts"], device), R)
        parts = [model.sample_logits({k: v[lo:lo + chunk] for k, v in members.items()}, cli.n_sample_steps, bf16)
                 for lo in range(0, cli.n_yaw, chunk)]
        xyz, valid_logit, edge_logit = (torch.cat(t) for t in zip(*parts))
        canonical = torch.einsum("mji,mkj->mki", R, xyz.double())  # x = R_m^T x_m
        centroid, max_distance = roof_frame(pts)
        np.savez_compressed(
            out_path,
            verts_norm=canonical.cpu().numpy().astype(np.float32),
            valid_logit=valid_logit.cpu().numpy().astype(np.float16),
            edge_logit=edge_logit.cpu().numpy().astype(np.float16),
            bbox_center=record["bbox_center"].numpy().astype(np.float64),
            bbox_scale=np.float64(record["bbox_scale"]),
            bbox_R=record["bbox_R"].numpy().astype(np.float64),
            centroid=centroid,
            max_distance=np.float64(max_distance),
        )
        n_done += 1
        if n_done % 25 == 0:
            print(f"[tta] shard {cli.shard}/{cli.n_shards}: {n_done} buildings", flush=True)
    print(f"[tta] shard {cli.shard}/{cli.n_shards}: done, {n_done} buildings -> {cli.out_dir.name}/", flush=True)


if __name__ == "__main__":
    main()
