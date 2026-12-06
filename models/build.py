"""Model construction for the training scripts and the Building3D tools.

``build_model`` takes a complete architecture dict (no defaults); ``load_checkpoint`` derives that
dict from a checkpoint's embedded ``args`` plus its state-dict shapes and loads the weights with
``strict=True``. ``script.py`` keeps its own loader and is not affected.

Checkpoints written before ``use_lidar_scalars`` / ``pos_enc_dim`` / ``edge_head_dim`` existed
(the released S23DR ones) lack those args keys; their values are read off the state dict instead,
and cross-checked against the args wherever the key is present.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch

from .denoiser import VertexDenoiser
from .diffusion import WireframeDiffusion
from .scene_encoder import SceneEncoder

# Read from the checkpoint args (they cannot be recovered from shapes alone).
ARGS_ARCH_KEYS = ("d_model", "n_heads", "d_ff", "n_layers", "n_pool", "n_encoder_full_layers",
                  "n_encoder_pool_cross_layers", "n_encoder_pool_layers", "k_verts",
                  "noise_sigma_xyz", "init_from_scene", "scene_init_jitter")
# Read off the state dict.
SHAPE_ARCH_KEYS = ("use_rgb", "use_lidar_scalars", "pos_enc_dim", "edge_head_dim", "init_from_encoder_head")
ARCH_KEYS = ARGS_ARCH_KEYS + SHAPE_ARCH_KEYS + ("sanitize",)


def build_model(arch: Mapping, cls: type[WireframeDiffusion] = WireframeDiffusion, **loss_kwargs) -> WireframeDiffusion:
    """Model from a dict holding every key of ``ARCH_KEYS``; ``loss_kwargs`` go to ``cls``."""
    missing = [k for k in ARCH_KEYS if k not in arch]
    if missing:
        raise KeyError(f"architecture keys missing: {missing}")
    encoder = SceneEncoder(
        d_model=arch["d_model"],
        n_heads=arch["n_heads"],
        d_ff=arch["d_ff"],
        n_full_layers=arch["n_encoder_full_layers"],
        n_pool=arch["n_pool"],
        n_pool_cross_layers=arch["n_encoder_pool_cross_layers"],
        n_pool_layers=arch["n_encoder_pool_layers"],
        use_rgb=arch["use_rgb"],
        predict_query_xyz=arch["init_from_encoder_head"],
        n_query=arch["k_verts"],
        use_lidar_scalars=arch["use_lidar_scalars"],
        pos_enc_dim=arch["pos_enc_dim"],
    )
    denoiser = VertexDenoiser(
        d_model=arch["d_model"],
        n_heads=arch["n_heads"],
        n_layers=arch["n_layers"],
        d_ff=arch["d_ff"],
        k_verts=arch["k_verts"],
        pos_enc_dim=arch["pos_enc_dim"],
        edge_head_dim=arch["edge_head_dim"],
    )
    return cls(
        encoder,
        denoiser,
        noise_sigma_xyz=arch["noise_sigma_xyz"],
        init_from_scene=arch["init_from_scene"],
        init_from_encoder_head=arch["init_from_encoder_head"],
        scene_init_jitter=arch["scene_init_jitter"],
        sanitize=arch["sanitize"],
        **loss_kwargs,
    )


def architecture_from_checkpoint(args: Mapping, state: Mapping, sanitize: bool | None) -> dict:
    """Architecture dict of a checkpoint. ``sanitize`` must be given iff ``args`` lacks it."""
    shape = {
        "use_rgb": "scene_encoder.rgb_mlp.0.weight" in state,
        "use_lidar_scalars": "scene_encoder.lidar_mlp.0.weight" in state,
        "pos_enc_dim": int(state["denoiser.vert_in.weight"].shape[1]) - 3,
        "edge_head_dim": (int(state["denoiser.edge_head.0.weight"].shape[0])
                          if "denoiser.edge_head.0.weight" in state else 0),
        "init_from_encoder_head": "scene_encoder.query_embed" in state,
    }
    for k in ("use_lidar_scalars", "pos_enc_dim", "edge_head_dim", "init_from_encoder_head"):
        if k in args and args[k] != shape[k]:
            raise ValueError(f"checkpoint args {k}={args[k]!r} contradict its weights ({shape[k]!r})")
    if "cache_version" in args and (args["cache_version"] != "sem_v7") != shape["use_rgb"]:
        raise ValueError(f"checkpoint cache_version={args['cache_version']!r} contradicts use_rgb={shape['use_rgb']}")
    # Ablation switches of the development code are not part of this release.
    if "disabled_point_features" in args and args["disabled_point_features"]:
        raise ValueError(f"unsupported disabled_point_features={args['disabled_point_features']!r}")
    if "disable_scene_anchor" in args and args["disable_scene_anchor"]:
        raise ValueError("unsupported disable_scene_anchor=True")
    if "sanitize" in args:
        if sanitize is not None and sanitize != args["sanitize"]:
            raise ValueError(f"--sanitize {sanitize} contradicts the checkpoint's sanitize={args['sanitize']}")
        sanitize = args["sanitize"]
    elif sanitize is None:
        raise ValueError("checkpoint args have no 'sanitize'; state it explicitly (--sanitize / --no-sanitize)")
    return {**{k: args[k] for k in ARGS_ARCH_KEYS}, **shape, "sanitize": bool(sanitize)}


def load_checkpoint(path: str | Path, device: torch.device,
                    cls: type[WireframeDiffusion] = WireframeDiffusion,
                    sanitize: bool | None = None) -> tuple[WireframeDiffusion, dict]:
    """(model in eval mode on ``device``, checkpoint args)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    arch = architecture_from_checkpoint(ckpt["args"], ckpt["model"], sanitize)
    model = build_model(arch, cls).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval(), ckpt["args"]
