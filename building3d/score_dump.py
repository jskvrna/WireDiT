"""Score a fused ``train_val`` TTA dump with the Building3D metrics (building3d/metrics.py, with WED).

Fuses every dump of ``--dump_dir`` exactly as ``building3d.export_submission`` does (same fusion
flags, vertices without an edge dropped as in the exported OBJ) and scores the result against the
ground-truth wireframe of the raw train split. This is the local check of the full TTA pipeline on
the held-out carve of train; the published tables are scored by the organisers' server on the
official test split.

    uv run python -m building3d.score_dump --dump_dir dumps/tallinn_val_m64 \\
        --raw_root datasets/building3d/extracted/Tallinn \\
        --n_yaw 64 --cluster_eps 0.04 --vote_frac 0.5 --edge_thresh 0.5 --edge_vote_frac 0.6 --valid_thresh -0.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from building3d.data import Z_UP_TO_Y_UP, drop_isolated, load_wireframe
from building3d.export_submission import FUSION_KEYS, add_fusion_args, fuse
from building3d.metrics import Counts, format_metrics, score_building


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump_dir", required=True, type=Path)
    p.add_argument("--raw_root", required=True, type=Path, help="Subset root holding train/wireframe")
    p.add_argument("--out", type=Path, default=None, help="Write metrics and counts as JSON")
    add_fusion_args(p)
    args = p.parse_args()

    dumps = sorted(args.dump_dir.glob("*.npz"))
    if not dumps:
        raise SystemExit(f"no dumps in {args.dump_dir}")
    total = Counts()
    for path in dumps:
        verts, edges, _, dump = fuse(path, args)
        gt_v, gt_e = load_wireframe(args.raw_root / "train" / "wireframe" / f"{path.stem}.obj")
        total = total + score_building(*drop_isolated(verts, edges), gt_v @ Z_UP_TO_Y_UP.T, gt_e,
                                       dump["centroid"], float(dump["max_distance"]))
    m = total.metrics()
    print(f"Building3D fused dump: {len(dumps)} buildings, fusion " +
          " ".join(f"{k}={getattr(args, k)}" for k in FUSION_KEYS))
    print(format_metrics(m))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"metrics": m, "counts": vars(total),
                                        "fusion": {k: getattr(args, k) for k in FUSION_KEYS}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
