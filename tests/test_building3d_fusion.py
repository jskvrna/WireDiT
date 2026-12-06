"""Yaw-ensemble fusion (building3d.fusion) on synthetic member predictions."""
import numpy as np
import pytest

from building3d.fusion import cluster_corners, consensus, member_subset


def make_dump(verts, valid_logit, edge_logit):
    """Minimal dump in an identity frame (normalised == metric == metric's frame)."""
    return {"verts_norm": np.asarray(verts, np.float32), "valid_logit": np.asarray(valid_logit, np.float16),
            "edge_logit": np.asarray(edge_logit, np.float16), "bbox_center": np.zeros(3), "bbox_scale": 1.0,
            "bbox_R": np.eye(3), "centroid": np.zeros(3), "max_distance": 1.0}


def edge_logits(k, m, edges):
    logits = np.full((m, k, k), -4.0, np.float32)
    for i, j in edges:
        logits[:, i, j] = logits[:, j, i] = 4.0
    return logits


def test_member_subset():
    assert member_subset(16, 4).tolist() == [0, 4, 8, 12]
    assert member_subset(64, 64).tolist() == list(range(64))
    with pytest.raises(ValueError):
        member_subset(4, 8)


def test_clustering_merges_close_corners():
    labels, n = cluster_corners(np.array([[0.0, 0, 0], [0.01, 0, 0], [1.0, 0, 0]]), np.array([0, 1, 0]), 2, 0.05)
    assert n == 2 and labels[0] == labels[1] != labels[2]


def test_single_member_reproduces_its_graph():
    verts = np.random.default_rng(0).normal(size=(1, 4, 3)).astype(np.float32)
    v, e, s = consensus(make_dump(verts, np.ones((1, 4)), edge_logits(4, 1, [(0, 1), (2, 3)])),
                        np.array([0]), 0.0, 0.0, 0.5, 0.5, 0.0)
    np.testing.assert_allclose(v, verts[0])
    assert {tuple(x) for x in e.tolist()} == {(0, 1), (2, 3)} and np.all(s == 1.0)


def test_corner_is_the_median_over_members():
    verts = np.zeros((5, 1, 3), np.float32)
    verts[-1, 0, 0] = 10.0
    v, _, _ = consensus(make_dump(verts, np.ones((5, 1)), edge_logits(1, 5, [])), np.arange(5), 20.0, 0.0, 0.5, 0.5, 0.0)
    assert v[0, 0] == pytest.approx(0.0)


def test_edge_vote_counts_only_copresent_members():
    verts = np.zeros((4, 2, 3), np.float32)
    verts[:, 1, 0] = 1.0
    valid = np.full((4, 2), -1.0)
    valid[:, 0] = 1.0
    valid[:2, 1] = 1.0                      # corner 1 only in members 0 and 1
    _, e, s = consensus(make_dump(verts, valid, edge_logits(2, 4, [(0, 1)])), np.arange(4), 0.02, 0.0, 0.5, 0.9, 0.0)
    assert e.tolist() == [[0, 1]] and s.tolist() == [1.0]


def test_vote_fraction_and_validity_threshold():
    verts = np.zeros((4, 2, 3), np.float32)
    verts[:, 1, 0] = 1.0
    valid = np.full((4, 2), -1.0)
    valid[:, 0] = 2.0
    dump = make_dump(verts, valid, edge_logits(2, 4, [(0, 1)]))
    assert len(consensus(dump, np.arange(4), 0.02, 0.5, 0.5, 0.5, 0.0)[0]) == 1   # corner 1 invalid
    assert len(consensus(dump, np.arange(4), 0.02, 0.5, 0.5, 0.5, -2.0)[0]) == 2  # looser gate keeps it
