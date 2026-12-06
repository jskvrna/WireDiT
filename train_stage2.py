"""Train the S23DR stage-2 refinement model on a stage-2 cache.

The cache pairs hull-cropped raw points with frozen stage-1 predictions (built by
scripts/precompute_stage1_wireframes.py and scripts/precompute_stage2_scenes.py), so stage 1 does not
run here. Every option comes from the YAML config; a flag of the same name overrides it.

    uv run torchrun --standalone --nproc_per_node=4 train_stage2.py --config configs/s23dr_stage2.yaml
"""
from data.dataset import load_exclude_ids
from data.stage2_dataset import Stage2CachedDataset, stage2_collate_fn
from models.build import build_model
from models.stage2 import Stage2Diffusion
from trainer import COMMON_OPTIONS, loss_kwargs, parse_args, run

OPTIONS = COMMON_OPTIONS + [("cache_variant", str, "data.cache_variant")]


def main() -> None:
    args = parse_args(__doc__, OPTIONS)
    arch = {k: getattr(args, k) for k in (
        "d_model", "n_heads", "d_ff", "n_layers", "n_pool", "n_encoder_full_layers", "n_encoder_pool_cross_layers",
        "n_encoder_pool_layers", "k_verts", "noise_sigma_xyz", "init_from_scene", "scene_init_jitter", "sanitize")}
    # Stage-2 caches always carry RGB; the stage-2 model has the S23DR (stage-1) architecture.
    arch |= {"use_rgb": True, "use_lidar_scalars": False, "pos_enc_dim": 48, "edge_head_dim": 0,
             "init_from_encoder_head": False}
    model = build_model(arch, Stage2Diffusion, **loss_kwargs(args))

    def dataset(split: str, augment: bool) -> Stage2CachedDataset:
        return Stage2CachedDataset(cache_dir=args.cache_dir, split=split, n_pts=args.n_pts, k_verts=args.k_verts,
                                   augment=augment, flip=True, yaw=True, jitter_sigma=args.jitter_sigma,
                                   variant=args.cache_variant)

    train_set = None
    if not args.eval_only:
        train_set = dataset(args.split, True)
        if args.exclude_ids:
            exclude, n_before = load_exclude_ids(args.exclude_ids), len(train_set.samples)
            train_set.samples = [r for r in train_set.samples if r["order_id"] not in exclude]
            print(f"[dataset] {args.split}: excluded {n_before - len(train_set.samples)} of {len(exclude)} "
                  f"listed scenes", flush=True)
    eval_set = dataset(args.eval_split, False) if args.eval_n > 0 else None
    run(args, model, train_set, eval_set, stage2_collate_fn, b3d=False)


if __name__ == "__main__":
    main()
