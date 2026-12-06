"""Run a frozen stage-1 checkpoint over every row of a sem_v10 cache split and save its
predictions for the stage-2 cache.

Writes one file per cache shard, with the same {NNN}-of-{TOTAL} index:
``{cache_dir}/{split}.stage1_pred.shard{NNN}-of-{TOTAL}.pkl``, a list of
``{"order_id", "pred_verts" (V, 3) float32 world, "pred_edges" (E, 2) int64}``.
Each row is sampled with a seed derived from ``--seed`` and its order id.

    uv run python -m scripts.precompute_stage1_wireframes --ckpt test_checkpoint.pth --no-sanitize \\
        --cache_dir cache/ --split train --n_sample_steps 50 --validity_thresh 0 --amp bf16 --seed 0 \\
        --shard_index 0 --total_shards 1
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from data.dataset import _SHARD_RE, _seed_from_order_id, _split_aliases, discover_shards
from models.build import load_checkpoint

BATCH_KEYS = ("scene_xyz", "scene_type_ids", "scene_gestalt_ids", "scene_gestalt_id2", "scene_gestalt_w1",
              "scene_ade_ids", "scene_geom_conf", "scene_sem_conf", "scene_rgb", "bbox_center", "bbox_scale",
              "bbox_R")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path, help="Stage-1 checkpoint")
    p.add_argument("--sanitize", action=argparse.BooleanOptionalAction, default=None,
                   help="Required for checkpoints whose args have no 'sanitize' (the released ones: --no-sanitize)")
    p.add_argument("--cache_dir", required=True, type=Path)
    p.add_argument("--split", required=True)
    p.add_argument("--cache_version", default="sem_v10")
    p.add_argument("--n_sample_steps", required=True, type=int)
    p.add_argument("--validity_thresh", required=True, type=float)
    p.add_argument("--amp", required=True, choices=["bf16", "off"], help="bf16 encoder and denoiser blocks, or fp32")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--total_shards", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    model, _ = load_checkpoint(args.ckpt, device, sanitize=args.sanitize)
    shards = discover_shards(args.cache_dir, args.split, args.cache_version)
    if not shards:
        raise FileNotFoundError(f"no {args.cache_version} shards for split {args.split} in {args.cache_dir}")

    for shard in shards[args.shard_index::args.total_shards]:
        nnn, tot = (int(g) for g in _SHARD_RE.search(shard.name).groups())
        out_path = shard.parent / f"{_split_aliases(args.split)}.stage1_pred.shard{nnn:03d}-of-{tot:03d}.pkl"
        if out_path.exists() and not args.overwrite:
            print(f"[stage1] exists, kept: {out_path.name}", flush=True)
            continue
        rows = pickle.loads(shard.read_bytes())
        out = []
        for row in rows:
            batch = {k: row[k].unsqueeze(0).to(device) for k in BATCH_KEYS}
            torch.manual_seed((args.seed ^ _seed_from_order_id(row["order_id"])) & 0x7FFFFFFFFFFFFFFF)
            verts, edges, _ = model.predict_wireframes(batch, args.n_sample_steps, args.validity_thresh, 0.5,
                                                       args.amp == "bf16")[0]
            out.append({"order_id": row["order_id"], "pred_verts": verts.astype(np.float32), "pred_edges": edges})
        tmp = out_path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(out))
        tmp.replace(out_path)
        print(f"[stage1] wrote {out_path.name} ({len(out)} rows)", flush=True)


if __name__ == "__main__":
    main()
