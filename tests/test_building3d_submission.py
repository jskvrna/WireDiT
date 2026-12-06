"""Submission export: fused OBJ in the Z-up frame and the flat ZIP round trip."""
from argparse import Namespace

import numpy as np

from building3d.data import Z_UP_TO_Y_UP, drop_isolated, load_wireframe
from building3d.export_submission import export_one, write_zip


def test_drop_isolated():
    verts = np.arange(12, dtype=np.float64).reshape(4, 3)
    v, e = drop_isolated(verts, np.array([[3, 1]]))
    np.testing.assert_array_equal(v, verts[[1, 3]])
    np.testing.assert_array_equal(e, [[1, 0]])


def test_export_one_and_zip(tmp_path):
    for d in ("dumps", "xyz", "obj"):
        (tmp_path / d).mkdir()
    # Three Y-up vertices in both members; the third has no edge and must not be exported.
    verts_yup = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.5, 0.5, 0.5]], np.float32)
    edge_logit = np.full((2, 3, 3), -10.0, np.float16)
    edge_logit[:, 0, 1] = edge_logit[:, 1, 0] = 10.0
    np.savez_compressed(tmp_path / "dumps" / "42.npz", verts_norm=np.repeat(verts_yup[None], 2, axis=0),
                        valid_logit=np.ones((2, 3), np.float16), edge_logit=edge_logit,
                        bbox_center=np.zeros(3), bbox_scale=np.float64(1.0), bbox_R=np.eye(3),
                        centroid=np.zeros(3), max_distance=np.float64(1.0))
    np.savetxt(tmp_path / "xyz" / "42.xyz", np.column_stack([[[-1, -1, -1], [2, 4, 4]], np.zeros((2, 5))]))
    args = Namespace(n_yaw=2, cluster_eps=0.01, vote_frac=0.5, edge_thresh=0.5, edge_vote_frac=0.6, valid_thresh=-0.5)
    assert export_one(tmp_path / "dumps" / "42.npz", tmp_path / "xyz" / "42.xyz", tmp_path / "obj", args) == (2, 1)
    verts, edges = load_wireframe(tmp_path / "obj" / "42.obj")
    np.testing.assert_allclose(verts, verts_yup[:2].astype(np.float64) @ Z_UP_TO_Y_UP)
    np.testing.assert_array_equal(edges, [[0, 1]])
    stats = write_zip({"42"}, tmp_path / "obj", tmp_path / "sub.zip")
    assert (stats["n_buildings"], stats["n_vertices"], stats["n_edges"]) == (1, 2, 1)
