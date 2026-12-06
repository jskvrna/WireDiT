"""Score a Building3D checkpoint on the held-out ``train_val`` split (building3d/metrics.py, with WED).

One sample per building (no test-time augmentation; for the fused yaw ensemble use
``building3d.tta_dump --split train_val`` and ``building3d.score_dump``). Inputs are read from the
raw ``.xyz`` files; the held-out buildings are the deterministic carve used for training
(``--val_frac`` / ``--val_seed`` must match the cache the model was trained with).

Edges are those whose pairwise adjacency probability exceeds ``--edge_thresh``. The metrics
re-implement the current public Building3D evaluator and are scored on the prediction without its
unconnected vertices, as building3d.export_submission writes it. The published tables are scored by
the organisers' server on the official test split, whose wireframes are not public.

Runs under torchrun to shard buildings over GPUs; counts are summed before the ratios are formed.

    uv run torchrun --standalone --nproc_per_node=4 -m building3d.eval --ckpt building3d_tallinn.pth \\
        --raw_root datasets/building3d/extracted/Tallinn --val_frac 0.1 --val_seed 0 \\
        --n_sample_steps 50 --precision fp32 --validity_thresh 0 --edge_thresh 0.5 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from building3d.data import EmptyWireframe, drop_isolated, read_building, val_pairs
from building3d.metrics import Counts, format_metrics, roof_frame, score_building
from building3d.model import scene_batch, set_precision
from models.build import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--raw_root", required=True, type=Path, help="Subset root holding train/xyz and train/wireframe")
    p.add_argument("--val_frac", required=True, type=float)
    p.add_argument("--val_seed", required=True, type=int)
    p.add_argument("--n_sample_steps", required=True, type=int)
    p.add_argument("--precision", required=True, choices=["fp32", "bf16"])
    p.add_argument("--validity_thresh", required=True, type=float, help="Logit threshold for a vertex slot")
    p.add_argument("--edge_thresh", required=True, type=float, help="Probability threshold for an edge")
    p.add_argument("--seed", required=True, type=int, help="Building i is sampled with seed + i")
    p.add_argument("--limit", type=int, default=0, help="Score only the first N buildings (0 = all)")
    p.add_argument("--out", type=Path, default=None, help="Write metrics and counts as JSON")
    return p.parse_args()


def main() -> None:
    cli = parse_args()
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    local_rank = int(os.environ["LOCAL_RANK"]) if distributed else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    bf16 = set_precision(cli.precision)
    model, args = load_checkpoint(cli.ckpt, device)

    pairs = val_pairs(cli.raw_root, cli.val_frac, cli.val_seed)
    if cli.limit > 0:
        pairs = pairs[:cli.limit]
    total, n_empty = Counts(), 0
    for i in range(rank, len(pairs), world):
        xyz_path, obj_path = pairs[i]
        try:
            record, pts = read_building(xyz_path, obj_path, args["k_verts"])
        except EmptyWireframe:  # left out of the training caches too
            n_empty += 1
            continue
        torch.manual_seed(cli.seed + i)
        batch = scene_batch(record, args["n_pts"], device)
        verts, edges, _ = model.predict_wireframes(batch, cli.n_sample_steps, cli.validity_thresh,
                                                   cli.edge_thresh, bf16)[0]
        total = total + score_building(*drop_isolated(verts, edges), record["wf_vertices_raw"],
                                       record["wf_edges_raw"], *roof_frame(pts))

    if distributed:
        gathered = [None] * world
        dist.all_gather_object(gathered, (total, n_empty))
        total = sum((g[0] for g in gathered), Counts())
        n_empty = sum(g[1] for g in gathered)
    if rank == 0:
        m = total.metrics()
        print(f"Building3D train_val: {total.n_buildings} buildings scored, {n_empty} with an empty wireframe "
              f"left out")
        print(format_metrics(m))
        if cli.out:
            cli.out.parent.mkdir(parents=True, exist_ok=True)
            cli.out.write_text(json.dumps({"metrics": m, "counts": vars(total), "n_empty_wireframe": n_empty},
                                          indent=2) + "\n")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
