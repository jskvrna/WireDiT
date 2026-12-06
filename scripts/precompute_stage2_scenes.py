"""Build the stage-2 cache: hull-cropped raw points around each stage-1 prediction. CPU only.

Pairs every stage-1 prediction shard (``scripts/precompute_stage1_wireframes.py``) with the raw
dataset tar of the same index, crops the COLMAP and depth points to the inflated convex hull of the
predicted vertices and over-samples them per provenance (the stage-2 loader picks n_pts/2 of each
per epoch). Rows whose stage-1 hull is degenerate are left out. Output:
``{cache_dir}/{split}.stage2.{naming_suffix}.shard{NNN}-of-{TOTAL}.pkl``.

The released stage-2 checkpoint used the ``v2`` cache: these default crop and over-sampling
settings, ``--naming_suffix v2``; that cache additionally left out the training scenes on which
stage 1 scored HSS < 0.1 (a per-scene score file that is not part of this release).

    uv run python -m scripts.precompute_stage2_scenes --cache_dir cache/ --split train \\
        --naming_suffix v2 --seed 0 --shard_index 0 --total_shards 1 --jobs 4
"""
import argparse
import hashlib
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data.dataset import DATASET_ID, _SHARD_RE, _split_aliases, decode_wds_sample, discover_tars
from data.preprocess import read_colmap_zip
from data.stage2_build import build_stage2_scene
from data.stage2_dataset import stage2_shard_filename


def _row_seed(base_seed: int, order_id: str) -> int:
    return (base_seed ^ int.from_bytes(hashlib.sha1(order_id.encode()).digest()[:8], "big")) & 0xFFFFFFFF


def process_shard(task: dict) -> str:
    """Build one stage-2 shard; returns a log line."""
    import webdataset as wds

    preds = pickle.loads(Path(task["pred_path"]).read_bytes())
    raw = {s["order_id"]: s for s in wds.WebDataset(task["tar_path"], shardshuffle=False, empty_check=False)
           .map(decode_wds_sample)}
    rows, n_degenerate = [], 0
    for pred in preds:
        oid = pred["order_id"]
        sample = raw[oid]
        scene = build_stage2_scene(
            raw_sample=sample,
            colmap_rec=read_colmap_zip(sample["colmap"], order="pycolmap"),
            pred_verts=pred["pred_verts"], pred_edges=pred["pred_edges"],
            above_m=task["above_m"], below_m=task["below_m"], side_m=task["side_m"],
            n_col_oversample=task["n_col_oversample"], n_dep_oversample=task["n_dep_oversample"],
            n_depth_per_image_cap=task["n_depth_per_image_cap"],
            rng=np.random.default_rng(_row_seed(task["base_seed"], oid)))
        if not scene["hull_valid"]:  # fewer than 4 non-coplanar stage-1 vertices: no hull to crop to
            n_degenerate += 1
            continue
        rows.append({**scene, "order_id": oid,
                     "wf_vertices_raw": np.asarray(sample["wf_vertices"], dtype=np.float32).reshape(-1, 3),
                     "wf_edges_raw": np.asarray(sample["wf_edges"], dtype=np.int64).reshape(-1, 2),
                     "wf_vertex_kept_mask": None, "wf_edge_kept_mask": None})
    out = Path(task["out_path"])
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rows))
    tmp.replace(out)
    return f"[stage2] wrote {out.name}: {len(rows)} rows, {n_degenerate} with a degenerate stage-1 hull left out"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True, type=Path, help="Holds the stage-1 predictions and downloads/")
    p.add_argument("--split", required=True)
    p.add_argument("--naming_suffix", required=True, help="Cache variant in the file name, e.g. v2")
    p.add_argument("--seed", required=True, type=int, help="Base seed; combined with the shard index and order id")
    p.add_argument("--dataset_id", default=DATASET_ID)
    p.add_argument("--above_m", type=float, default=0.5, help="Hull inflation above (m)")
    p.add_argument("--below_m", type=float, default=0.5, help="Hull inflation below (m)")
    p.add_argument("--side_m", type=float, default=0.5, help="Hull inflation sideways (m)")
    p.add_argument("--n_col_oversample", type=int, default=10_000, help="COLMAP points kept per row")
    p.add_argument("--n_dep_oversample", type=int, default=10_000, help="Depth points kept per row")
    p.add_argument("--n_depth_per_image_cap", type=int, default=30_000, help="Depth pixels per image before the crop")
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--total_shards", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1, help="Shards built in parallel processes")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    split = _split_aliases(args.split)
    preds = sorted(args.cache_dir.glob(f"{split}.stage1_pred.shard*-of-*.pkl"),
                   key=lambda q: int(_SHARD_RE.search(q.name).group(1)))
    if not preds:
        raise FileNotFoundError(f"no stage-1 predictions for split {split} in {args.cache_dir}")
    tars = dict(discover_tars(args.cache_dir, args.dataset_id, split))
    tasks = []
    for pred in preds[args.shard_index::args.total_shards]:
        nnn, tot = (int(g) for g in _SHARD_RE.search(pred.name).groups())
        out = pred.parent / stage2_shard_filename(split, nnn, tot, variant=args.naming_suffix)
        if out.exists() and not args.overwrite:
            print(f"[stage2] exists, kept: {out.name}", flush=True)
            continue
        tasks.append({"pred_path": str(pred), "tar_path": tars[nnn], "out_path": str(out),
                      "base_seed": args.seed + nnn, "above_m": args.above_m, "below_m": args.below_m,
                      "side_m": args.side_m, "n_col_oversample": args.n_col_oversample,
                      "n_dep_oversample": args.n_dep_oversample, "n_depth_per_image_cap": args.n_depth_per_image_cap})
    # spawn: the depth unprojection's BLAS threads do not survive fork.
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
        for line in pool.map(process_shard, tasks):
            print(line, flush=True)


if __name__ == "__main__":
    main()
