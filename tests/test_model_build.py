"""Model construction: the S23DR module tree is unchanged by the Building3D options, checkpoints
rebuild from their args + shapes, and a tiny Building3D model samples end to end on CPU."""
import json
import sys

import numpy as np
import pytest
import torch

from config_utils import resolve_options
from data.dataset import load_exclude_ids
from models.build import architecture_from_checkpoint, build_model
from models.denoiser import VertexDenoiser
from models.scene_encoder import SceneEncoder

TINY = dict(d_model=32, n_heads=4, d_ff=64, n_layers=2, n_pool=16, n_encoder_full_layers=1,
            n_encoder_pool_cross_layers=1, n_encoder_pool_layers=1, k_verts=8, noise_sigma_xyz=0.5,
            init_from_scene=True, scene_init_jitter=0.05)
B3D = dict(TINY, use_rgb=True, use_lidar_scalars=True, pos_enc_dim=60, edge_head_dim=16,
           init_from_encoder_head=False, sanitize=True)
S23DR = dict(TINY, use_rgb=True, use_lidar_scalars=False, pos_enc_dim=48, edge_head_dim=0,
             init_from_encoder_head=False, sanitize=False)


def shapes(module):
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def test_default_modules_equal_explicit_s23dr_options():
    """script.py constructs the modules without the new arguments; its tree must be unchanged."""
    torch.manual_seed(0)
    a = (SceneEncoder(d_model=32, n_heads=4, d_ff=64), VertexDenoiser(d_model=32, n_heads=4, d_ff=64))
    torch.manual_seed(0)
    b = (SceneEncoder(d_model=32, n_heads=4, d_ff=64, use_lidar_scalars=False, pos_enc_dim=48),
         VertexDenoiser(d_model=32, n_heads=4, d_ff=64, pos_enc_dim=48, edge_head_dim=0))
    for x, y in zip(a, b):
        assert list(x.state_dict()) == list(y.state_dict())
        assert all(torch.equal(x.state_dict()[k], y.state_dict()[k]) for k in x.state_dict())
    assert shapes(a[0])["point_mlp.0.weight"] == (32, 118) and shapes(a[1])["edge_head.weight"] == (1, 64)


def test_building3d_shapes_and_checkpoint_round_trip():
    model = build_model(B3D)
    s = shapes(model)
    assert s["scene_encoder.point_mlp.0.weight"] == (32, 146) and s["scene_encoder.lidar_mlp.0.weight"] == (16, 2)
    assert s["denoiser.vert_in.weight"] == (32, 63) and s["denoiser.edge_head.0.weight"] == (16, 64)
    args = {**TINY, "cache_version": "b3d_v2", "use_lidar_scalars": True, "pos_enc_dim": 60, "edge_head_dim": 16,
            "sanitize": True}
    assert architecture_from_checkpoint(args, model.state_dict(), None) == B3D
    rebuilt = build_model(architecture_from_checkpoint(args, model.state_dict(), None))
    rebuilt.load_state_dict(model.state_dict(), strict=True)


def test_legacy_args_are_read_off_the_shapes():
    model = build_model(S23DR)
    legacy = {**TINY, "cache_version": "sem_v10"}  # released S23DR args: no lidar/pos_enc/edge-head/sanitize keys
    with pytest.raises(ValueError, match="sanitize"):
        architecture_from_checkpoint(legacy, model.state_dict(), None)
    assert architecture_from_checkpoint(legacy, model.state_dict(), False) == S23DR
    with pytest.raises(ValueError, match="pos_enc_dim"):
        architecture_from_checkpoint({**legacy, "pos_enc_dim": 60}, model.state_dict(), False)
    with pytest.raises(ValueError, match="sanitize"):
        architecture_from_checkpoint({**legacy, "sanitize": True}, model.state_dict(), False)


def test_building3d_sampling_smoke():
    torch.manual_seed(0)
    model = build_model(B3D).eval()
    n = 64
    batch = {"scene_xyz": torch.randn(2, n, 3), "scene_type_ids": torch.zeros(2, n, dtype=torch.long),
             "scene_gestalt_ids": torch.full((2, n), -1), "scene_gestalt_id2": torch.full((2, n), -1),
             "scene_gestalt_w1": torch.zeros(2, n), "scene_ade_ids": torch.zeros(2, n, dtype=torch.long),
             "scene_geom_conf": torch.ones(2, n), "scene_sem_conf": torch.zeros(2, n),
             "scene_rgb": torch.randint(0, 256, (2, n, 3), dtype=torch.uint8), "scene_nir": torch.rand(2, n) * 255,
             "scene_intensity": torch.rand(2, n), "bbox_center": torch.tensor([[5e5, 40.0, -6.5e6]] * 2),
             "bbox_scale": torch.tensor([7.0, 7.0]), "bbox_R": torch.eye(3).expand(2, 3, 3)}
    x, valid, edge = model.sample_logits(batch, n_steps=3, bf16=False)
    assert x.shape == (2, 8, 3) and valid.shape == (2, 8) and edge.shape == (2, 8, 8)
    for verts, edges, scores in model.predict_wireframes(batch, 3, -1e9, 0.0, False):
        assert verts.dtype == np.float64 and verts.shape == (8, 3) and edges.shape[1] == 2
        assert len(scores) == len(edges) and (edges[:, 0] < edges[:, 1]).all()


def test_exclude_ids(tmp_path):
    assert len(load_exclude_ids("wrong_train_scenes.json")) == 154
    for bad in ("{}", '{"scenes": []}', '{"scenes": [{"order_id": ""}]}', "not json"):
        (tmp_path / "x.json").write_text(bad)
        with pytest.raises((ValueError, KeyError)):
            load_exclude_ids(tmp_path / "x.json")


def test_config_resolution():
    from argparse import Namespace
    opts = [("lr", float, "train.lr"), ("compile", bool, "train.compile"), ("exclude_ids", str, "data.exclude_ids")]
    args = Namespace(lr=None, compile=None, exclude_ids=None)
    resolve_options(args, {"train": {"lr": "1e-5", "compile": True}, "data": {"exclude_ids": None}}, opts,
                    nullable={"exclude_ids"})
    assert (args.lr, args.compile, args.exclude_ids) == (1e-5, True, None)
    with pytest.raises(KeyError):
        resolve_options(Namespace(lr=None, compile=None, exclude_ids=None), {"train": {"lr": 1.0}}, opts)
    with pytest.raises(TypeError):
        resolve_options(Namespace(lr=None, compile=None, exclude_ids=None),
                        {"train": {"lr": 1.0, "compile": "yes"}, "data": {"exclude_ids": None}}, opts,
                        nullable={"exclude_ids"})


def test_export_checkpoint(tmp_path, monkeypatch, capsys):
    from tools import export_checkpoint
    model = build_model(B3D)
    args = {**TINY, "cache_version": "b3d_v2", "use_lidar_scalars": True, "pos_enc_dim": 60, "edge_head_dim": 16,
            "n_pts": 64, "n_sample_steps": 50, "validity_thresh": 0.0, "lr": 1e-3,
            "cache_dir": "/private/path/cache", "ckpt_dir": "runs/x", "wandb_name": "run-name-123"}
    torch.save({"model": model.state_dict(), "optimizer": {}, "scheduler": {}, "step": 7, "epoch": 1, "args": args},
               tmp_path / "in.pt")
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tmp_path / "in.pt"), "--output", str(tmp_path / "out.pth"),
                                      "--sanitize"])
    export_checkpoint.main()
    out = torch.load(tmp_path / "out.pth", weights_only=True)
    assert set(out) == {"model", "step", "epoch", "args"} and out["args"]["sanitize"] is True
    assert not {"cache_dir", "ckpt_dir", "wandb_name"} & set(out["args"])
    printed = capsys.readouterr().out
    assert "private" not in printed and "run-name" not in printed and "sha256" in printed
    torch.save({"model": model.state_dict(), "step": 7, "epoch": 1, "args": {**args, "new_key": 1}}, tmp_path / "b.pt")
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tmp_path / "b.pt"), "--output", str(tmp_path / "b.pth"),
                                      "--sanitize"])
    with pytest.raises(SystemExit, match="new_key"):
        export_checkpoint.main()
    json.dumps(out["args"])  # plain values only
