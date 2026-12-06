"""Turn a training checkpoint into a release checkpoint.

Keeps ``model``, ``step``, ``epoch`` and the ``args`` keys the model builder, the samplers and a
reader of the training setup need (``KEEP``); drops optimizer / scheduler state and every path,
logging, runtime or job-related key (``DROP``). An args key in neither list is an error, so nothing
new leaves unreviewed. ``sanitize`` is added when the training code predates the key (state it with
``--sanitize`` / ``--no-sanitize``). The result is checked against the model builder; its SHA-256 is
printed. No value from the input's args is printed.

    uv run python -m tools.export_checkpoint --input final.pt --output building3d_tallinn.pth --sanitize
"""
import argparse
import hashlib
from pathlib import Path

import torch

from models.build import architecture_from_checkpoint

KEEP = frozenset({
    # architecture
    "d_model", "n_heads", "n_layers", "d_ff", "n_pool", "n_encoder_full_layers", "n_encoder_pool_cross_layers",
    "n_encoder_pool_layers", "k_verts", "pos_enc_dim", "edge_head_dim", "use_lidar_scalars",
    "init_from_encoder_head", "disabled_point_features", "disable_scene_anchor", "sanitize",
    # data / normalisation
    "cache_version", "n_pts",
    # sampler
    "noise_sigma_xyz", "init_from_scene", "scene_init_jitter", "n_sample_steps", "validity_thresh",
    # training setup (no paths)
    "lr", "batch_size", "n_epochs", "amp", "grad_clip", "split", "eval_split", "select_metric",
    "point_dropout", "scale_min", "scale_max", "scale_anisotropic", "jitter_sigma", "loss_flow_weight",
    "loss_endpoint_weight", "loss_validity_weight", "loss_edge_weight", "loss_huber_beta", "loss_flow_norm",
    "loss_endpoint_norm", "focal_gamma", "focal_alpha", "real_slot_weight", "null_slot_weight", "cfg_dropout_p",
})
DROP = frozenset({
    # paths
    "cache_dir", "ckpt_dir", "config", "resume", "finetune", "exclude_ids",
    # logging
    "wandb", "wandb_entity", "wandb_mode", "wandb_project", "wandb_name", "log_every",
    # runtime / job
    "device", "num_workers", "prefetch_factor", "shuffle_buffer", "compile", "save_every", "eval_every",
    "eval_n", "eval_batch_size", "eval_metric_workers", "eval_only", "check_finite_every", "snapshot_every",
    "max_rollbacks", "rollback_recovery_window", "rollback_lr_decay", "n_samples",
    # unused by this release
    "dataset_id", "use_depth", "guidance_scale", "guidance_valid", "guidance_edge", "guidance_t_lo",
    "guidance_t_hi", "encoder_head_supervision_weight", "encoder_head_supervision_frac",
    "encoder_head_blend_frac", "enable_iou_loss", "loss_iou_weight", "loss_iou_t_min", "loss_iou_gate_m",
    "loss_iou_step_m", "loss_iou_max_samples", "loss_iou_norm",
})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--sanitize", action=argparse.BooleanOptionalAction, default=None,
                   help="Required when the checkpoint's args have no 'sanitize'")
    cli = p.parse_args()
    if cli.output.exists():
        raise SystemExit(f"{cli.output} exists")

    ckpt = torch.load(cli.input, map_location="cpu", weights_only=True)
    args = ckpt["args"]
    unknown = sorted(set(args) - KEEP - DROP)
    if unknown:
        raise SystemExit(f"args keys in neither KEEP nor DROP: {unknown}")
    kept = {k: args[k] for k in sorted(KEEP & set(args))}
    arch = architecture_from_checkpoint(kept, ckpt["model"], cli.sanitize)
    kept["sanitize"] = arch["sanitize"]
    torch.save({"model": ckpt["model"], "step": ckpt["step"], "epoch": ckpt["epoch"], "args": kept}, cli.output)

    reloaded = torch.load(cli.output, map_location="cpu", weights_only=True)
    if architecture_from_checkpoint(reloaded["args"], reloaded["model"], None) != arch:
        raise SystemExit("re-read checkpoint builds a different architecture")
    n_params = sum(t.numel() for t in reloaded["model"].values())
    print(f"kept {len(kept)} args keys, dropped {len(set(args) - set(kept))}; "
          f"{len(reloaded['model'])} tensors, {n_params} parameters")
    print(f"sha256 {hashlib.sha256(cli.output.read_bytes()).hexdigest()}  {cli.output.name}")


if __name__ == "__main__":
    main()
