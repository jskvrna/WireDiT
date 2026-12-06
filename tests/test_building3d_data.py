"""Building3D inputs on a synthetic roof (no dataset content): files, frame, record, carve, resample."""
import numpy as np
import pytest
import torch

from building3d.data import (EmptyWireframe, Z_UP_TO_Y_UP, is_val, load_wireframe, load_xyz, read_building,
                             write_wireframe)
from data.dataset import collate_fn
from data.transforms import seeded_point_resample

OFFSET = np.array([500_000.0, 6_500_000.0, 40.0])  # UTM-like magnitude, where float32 has a 0.5 m ulp


@pytest.fixture
def building(tmp_path):
    """A gable roof: 2,000 points with rgb/NIR/intensity, 6 corners, 7 edges (Z-up, UTM-like)."""
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [12, 8], size=(2000, 2))
    z = 6.0 - 0.5 * np.abs(xy[:, 1] - 4.0)
    pc = np.column_stack([xy, z, rng.integers(0, 256, (2000, 4)), rng.uniform(0, 1, 2000)])
    pc[:, :3] += OFFSET
    verts = np.array([[0, 0, 4], [12, 0, 4], [12, 8, 4], [0, 8, 4], [0, 4, 6], [12, 4, 6]], float) + OFFSET
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [4, 5], [0, 4], [1, 5]])
    (tmp_path / "xyz").mkdir()
    np.savetxt(tmp_path / "xyz" / "b1.xyz", pc, fmt="%.6f")
    write_wireframe(tmp_path / "b1.obj", verts, edges)
    return tmp_path / "xyz" / "b1.xyz", tmp_path / "b1.obj", verts, edges


def test_up_axis_is_a_proper_rotation():
    assert np.isclose(np.linalg.det(Z_UP_TO_Y_UP), 1.0)
    np.testing.assert_allclose(np.array([0.0, 0.0, 1.0]) @ Z_UP_TO_Y_UP.T, [0.0, 1.0, 0.0])


def test_obj_round_trip_dedups_and_sorts(building, tmp_path):
    _, obj, verts, edges = building
    v, e = load_wireframe(obj)
    np.testing.assert_array_equal(v, verts)
    np.testing.assert_array_equal(e, np.unique(np.sort(edges, axis=1), axis=0))
    (tmp_path / "dup.obj").write_text("v 0 0 0\nv 1 0 0\nl 2 1\nl 1 2\n")
    assert load_wireframe(tmp_path / "dup.obj")[1].tolist() == [[0, 1]]


def test_xyz_loading(tmp_path):
    p = tmp_path / "a.xyz"
    p.write_text("1 2 3 10 20 30 300 40000\n1 2 4 10 20 30 99 20000\n")
    pc = load_xyz(p)
    assert pc[0, 6] == 255.0 and pc[0, 7] == pytest.approx(40000 / 65535)  # raw uint16 intensity rescaled
    p.write_text("1 2 3 10 20 30\n")
    with pytest.raises(ValueError):
        load_xyz(p)


def test_record(building):
    xyz, obj, verts, _ = building
    rec, pts = read_building(xyz, obj, k_verts=64)
    assert rec["scene_xyz"].shape == (2000, 3) and rec["scene_nir"].shape == (2000,)
    assert (rec["verts_gt"][:6, 3] == 1).all() and (rec["verts_gt"][6:, 3] == -1).all() and rec["n_gt_verts"] == 6
    assert ((rec["scene_xyz"].norm(dim=-1) < 1.0).float().mean() - 0.95).abs() < 0.01  # P95 radius scale
    assert (rec["scene_gestalt_ids"] == -1).all() and (rec["scene_ade_ids"] == 0).all()
    # De-normalising in float64 recovers the Y-up ground truth to float32 rounding of the offsets,
    # not to the 0.5 m float32 grid at this magnitude.
    world = rec["verts_gt"][:6, :3].double() * rec["bbox_scale"].double() + rec["bbox_center"].double()
    np.testing.assert_allclose(world.numpy(), verts @ Z_UP_TO_Y_UP.T, atol=1e-5)
    np.testing.assert_array_equal(rec["wf_vertices_raw"], verts @ Z_UP_TO_Y_UP.T)
    np.testing.assert_allclose(pts, load_xyz(xyz)[:, :3] @ Z_UP_TO_Y_UP.T)


def test_record_without_ground_truth_and_empty_wireframe(building, tmp_path):
    xyz = building[0]
    rec, _ = read_building(xyz, None, k_verts=16)
    assert rec["n_gt_verts"] == 0 and (rec["verts_gt"][:, 3] == -1).all()
    (tmp_path / "empty.obj").write_text("")
    with pytest.raises(EmptyWireframe):
        read_building(xyz, tmp_path / "empty.obj", k_verts=16)


def test_val_carve_is_deterministic():
    ids = [str(i) for i in range(5000)]
    a = {i for i in ids if is_val(i, 0.1, 0)}
    assert a == {i for i in ids if is_val(i, 0.1, 0)} and 0.08 < len(a) / len(ids) < 0.12
    assert a != {i for i in ids if is_val(i, 0.1, 1)}


def test_seeded_resample_and_collate(building):
    rec, _ = read_building(building[0], building[1], k_verts=64)
    a, b = seeded_point_resample(dict(rec), 1024), seeded_point_resample(dict(rec), 1024)
    assert torch.equal(a["scene_xyz"], b["scene_xyz"]) and torch.equal(a["scene_nir"], b["scene_nir"])
    up = seeded_point_resample(dict(rec), 4096)
    assert up["scene_xyz"].shape == (4096, 3) and torch.equal(up["scene_xyz"][:2000], rec["scene_xyz"])
    batch = collate_fn([a, b])
    assert batch["scene_xyz"].shape == (2, 1024, 3) and batch["scene_intensity"].shape == (2, 1024)


def test_train_augmentation(building):
    from data.transforms import apply_train_transforms
    rec, _ = read_building(building[0], building[1], k_verts=64)
    g = torch.Generator().manual_seed(0)
    out = apply_train_transforms(dict(rec), n_pts=1024, yaw=False, flip=False, jitter_sigma=0.0, point_dropout=0.5,
                                 scale_range=(0.9, 1.1), scale_anisotropic=True, generator=g)
    assert out["scene_xyz"].shape == (1024, 3) and out["scene_nir"].shape == (1024,)
    # Scene and GT get the same per-axis factor: their ratio is constant per axis.
    s = out["verts_gt"][:4, :3] / rec["verts_gt"][:4, :3]  # eave corners: no coordinate at the centre
    assert torch.allclose(s, s[:1].expand_as(s), rtol=1e-5) and not torch.allclose(s[0], s[0, :1])
