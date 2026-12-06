"""Fuse the M yaw-rotated predictions of one building (a ``building3d.tta_dump`` file).

Corners: the valid slots of all members are clustered in the metric's normalised roof frame by a
greedy non-maximum suppression whose score is the number of distinct members with a corner within
``eps``; a cluster's position is the median over members of each member's mean corner in it, and
it is kept when at least ``vote_frac`` of the members have a corner in it.
Edges: per member, a cluster pair takes the highest edge probability among that member's corners
in the two clusters; the edge is kept when, among the members present in both clusters, a fraction
of at least ``edge_vote_frac`` has that probability above ``edge_thresh``. Its score is the fraction.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial.distance import cdist


def member_subset(m_total: int, n: int) -> np.ndarray:
    """``n`` evenly spaced member indices out of ``m_total`` (member 0, the identity yaw, included)."""
    if not 1 <= n <= m_total:
        raise ValueError(f"cannot pick {n} of {m_total} members")
    return np.unique(np.round(np.linspace(0, m_total, n, endpoint=False)).astype(int))


def cluster_corners(pts: np.ndarray, member: np.ndarray, n_members: int, eps: float) -> tuple[np.ndarray, int]:
    """Cluster labels (n,) and cluster count for corners ``pts`` (n, 3) of members ``member`` (n,)."""
    n = len(pts)
    if eps <= 0:
        return np.arange(n), n
    near = cdist(pts, pts) <= eps
    onehot = np.zeros((n, n_members), dtype=bool)
    onehot[np.arange(n), member] = True
    labels = np.full(n, -1, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    n_clusters = 0
    while alive.any():
        support = (near[:, alive] @ onehot[alive]).sum(axis=1)  # distinct members nearby
        support[~alive] = -1
        selected = near[int(np.argmax(support))] & alive
        labels[selected] = n_clusters
        alive &= ~selected
        n_clusters += 1
    return labels, n_clusters


def consensus(dump: Mapping[str, np.ndarray], members: np.ndarray, eps: float, vote_frac: float,
              edge_thresh: float, edge_vote_frac: float, valid_thresh: float,
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vertices (V, 3) metres in the dump's Y-up frame, edges (E, 2), edge scores (E,))."""
    centroid, radius = dump["centroid"], float(dump["max_distance"])
    world = (dump["verts_norm"][members].astype(np.float64) * float(dump["bbox_scale"])) @ dump["bbox_R"] \
        + dump["bbox_center"]
    frame = (world - centroid) / radius                                        # (M, K, 3)
    valid = dump["valid_logit"][members].astype(np.float32) > valid_thresh     # (M, K)
    with np.errstate(over="ignore"):  # exp overflows to inf for very negative logits: probability exactly 0
        edge_prob = 1.0 / (1.0 + np.exp(-dump["edge_logit"][members].astype(np.float32)))
    n_members = len(members)
    m_idx, k_idx = np.nonzero(valid)
    if m_idx.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64), np.zeros(0)

    labels, n_clusters = cluster_corners(frame[m_idx, k_idx], m_idx, n_members, eps)
    present = np.zeros((n_members, n_clusters), dtype=bool)
    present[m_idx, labels] = True
    sums = np.zeros((n_members, n_clusters, 3))
    counts = np.zeros((n_members, n_clusters))
    np.add.at(sums, (m_idx, labels), frame[m_idx, k_idx])
    np.add.at(counts, (m_idx, labels), 1.0)
    with np.errstate(all="ignore"):
        centers = np.nanmedian(np.where(counts[..., None] > 0, sums / np.maximum(counts, 1)[..., None], np.nan),
                               axis=0)
    support = present.sum(axis=0)
    keep_corner = (support / n_members >= max(vote_frac, 1e-9)) & (support >= 1)
    if not keep_corner.any():
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64), np.zeros(0)

    # Per member, the highest edge probability between corners of each cluster pair.
    label_of = np.full(valid.shape, -1, dtype=np.int64)
    label_of[m_idx, k_idx] = labels
    pm, pi, pj = np.nonzero(valid[:, :, None] & valid[:, None, :])
    pooled = np.full((n_members, n_clusters, n_clusters), -np.inf, dtype=np.float32)
    np.maximum.at(pooled, (pm, label_of[pm, pi], label_of[pm, pj]), edge_prob[pm, pi, pj])
    pooled[:, np.arange(n_clusters), np.arange(n_clusters)] = -np.inf

    copresent = present[:, :, None] & present[:, None, :]
    denominator = copresent.sum(axis=0)
    votes = ((pooled > edge_thresh) & copresent).sum(axis=0)
    vote = np.where(denominator > 0, votes / np.maximum(denominator, 1), 0.0)
    keep_edge = (keep_corner[:, None] & keep_corner[None, :] & (denominator > 0) & (vote >= edge_vote_frac)
                 & np.triu(np.ones((n_clusters, n_clusters), dtype=bool), k=1))
    remap = np.full(n_clusters, -1, dtype=np.int64)
    remap[keep_corner] = np.arange(int(keep_corner.sum()))
    src, dst = np.nonzero(keep_edge)
    verts = centers[keep_corner] * radius + centroid
    return verts, np.stack([remap[src], remap[dst]], axis=1), vote[src, dst]
