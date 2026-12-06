"""Train the stage-1 WireDiT model (S23DR stage 1) or the single-stage Building3D model.

Every option comes from the YAML config (see configs/); a flag of the same name overrides it.

    uv run torchrun --standalone --nproc_per_node=4 train.py --config configs/s23dr_stage1.yaml
    uv run torchrun --standalone --nproc_per_node=4 train.py --config configs/building3d_tallinn.yaml
"""
from data.dataset import HoHoCachedDataset, RAW_POINT_CACHE_VERSIONS, collate_fn, load_exclude_ids
from models.build import build_model
from trainer import COMMON_OPTIONS, loss_kwargs, parse_args, run

OPTIONS = COMMON_OPTIONS + [
    ("cache_version", str, "data.cache_version"),
    ("pos_enc_dim", int, "model.pos_enc_dim"),
    ("edge_head_dim", int, "model.edge_head_dim"),
    ("use_lidar_scalars", bool, "model.use_lidar_scalars"),
    ("point_dropout", float, "train.point_dropout"),
    ("scale_min", float, "train.scale_min"),
    ("scale_max", float, "train.scale_max"),
    ("scale_anisotropic", bool, "train.scale_anisotropic"),
]


def main() -> None:
    args = parse_args(__doc__, OPTIONS)
    arch = {k: getattr(args, k) for k in (
        "d_model", "n_heads", "d_ff", "n_layers", "n_pool", "n_encoder_full_layers", "n_encoder_pool_cross_layers",
        "n_encoder_pool_layers", "k_verts", "noise_sigma_xyz", "init_from_scene", "scene_init_jitter",
        "use_lidar_scalars", "pos_enc_dim", "edge_head_dim", "sanitize")}
    arch |= {"use_rgb": args.cache_version != "sem_v7", "init_from_encoder_head": False}
    model = build_model(arch, **loss_kwargs(args))

    def dataset(split: str, augment: bool, exclude: frozenset) -> HoHoCachedDataset:
        return HoHoCachedDataset(
            cache_dir=args.cache_dir, split=split, n_pts=args.n_pts, augment=augment, flip=True, yaw=True,
            jitter_sigma=args.jitter_sigma, cache_version=args.cache_version, point_dropout=args.point_dropout,
            scale_range=(args.scale_min, args.scale_max), scale_anisotropic=args.scale_anisotropic,
            exclude_ids=exclude)

    exclude = load_exclude_ids(args.exclude_ids) if args.exclude_ids else frozenset()
    train_set = None if args.eval_only else dataset(args.split, True, exclude)
    eval_set = dataset(args.eval_split, False, frozenset()) if args.eval_n > 0 else None
    run(args, model, train_set, eval_set, collate_fn, b3d=args.cache_version in RAW_POINT_CACHE_VERSIONS)


if __name__ == "__main__":
    main()
