"""Building3D metrics: WED, ACO, CP, CR, CF1, EP, ER, EF1.

Independent re-implementation of the protocol of the public Building3D evaluator
(github.com/geospatial-lab/Building3D, ``eval/ap_calculator.py`` at commit 4fa0108, 2024-04-12, the
current version), which accompanies R. Wang, S. Huang, H. Yang, "Building3D: An Urban-Scale Dataset
and Benchmarks for Learning Roof Structures from Point Clouds", ICCV 2023. The upstream code has no
licence; none of it is included here. Whether the organisers' server runs exactly that code is not
known.

Frame and units. Coordinates are normalised by the roof frame (``roof_frame``: point-cloud mean,
largest distance from it), as the public data loader does before evaluation; all
matching thresholds apply in that frame. Per building, with M = MATCH_RADIUS = 0.1 (normalised):

1. Edges. Each edge is sampled at LINE_SAMPLES = 20 evenly spaced points including both endpoints;
   the distance of a predicted and a ground-truth edge is the symmetric Hausdorff distance of the
   two point sets. Predicted and ground-truth edges are matched one-to-one by a minimum-cost
   (Hungarian) assignment; a pair is a true-positive edge when its distance is at most M.
2. Corners, first pass: the distinct endpoints of the true-positive predicted edges are true-positive
   corners. Their offset is, for each such predicted endpoint, the distance to the nearest distinct
   endpoint of the matched ground-truth edges.
3. Corners, second pass: the remaining distinct predicted corners (every predicted corner, used by
   an edge or not) and the remaining distinct ground-truth corners are matched by a Hungarian
   assignment on Euclidean distance; pairs at most M apart are true positives, their distances are
   offsets too.
4. Counts: predicted corners = all predicted vertices (duplicates included), ground-truth corners =
   all ground-truth vertices, predicted / ground-truth edges = all edges.
5. WED (as the public code computes it): after the matching, the public code compares the
   ground-truth wireframe with itself (it rebuilds the "prediction" from the ground-truth edge
   vertices), so WED = (sum of corner offsets + length of every ground-truth edge whose sorted
   first-occurrence vertex pair is not stored as a ground-truth edge, counted for that pair and
   again for each unmatched stored row) / total ground-truth edge length. For ground truth with
   distinct vertices and ascending edge indices (building3d.data.load_wireframe output) this is the
   summed corner offsets over the total ground-truth edge length. A prediction without edges is an
   "empty model": corners are matched directly as in the second pass, no predicted or true-positive
   edges (the ground-truth edges still count), WED = 1.
   WED is a ratio of lengths, so it does not depend on the units.

Aggregation over a split: counts and offsets are summed, ACO = offset sum / true-positive corners
(reported in metres: each building's normalised offsets are multiplied by its radius), precision /
recall / F1 from the summed counts, WED = mean over buildings (the public code divides the summed
WED by the size of the last batch it was given, which is the mean when all buildings are passed at
once). Ratios with a zero denominator are 0 (ACO is NaN without true-positive corners).

Deliberate deviation: for a building with predicted edges but no true-positive edge, the public
code raises (minimum over an empty distance matrix). Here such a building has no first-pass
corners and no offset from it, every predicted and ground-truth corner goes to the second pass, and
it contributes its predicted and ground-truth edges with zero true positives. Ground truth without
edges is rejected (the public code raises on it when the prediction has edges, and WED would divide
by zero).
"""
from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

MATCH_RADIUS = 0.1
LINE_SAMPLES = 20


def roof_frame(points: np.ndarray) -> tuple[np.ndarray, float]:
    """(centroid, radius) of a roof point cloud (N, 3): the mean and the largest distance to it."""
    points = np.asarray(points, dtype=np.float64)
    centroid = points.mean(axis=0)
    return centroid, max(float(np.linalg.norm(points - centroid, axis=1).max()), 1e-9)


@dataclass
class Counts:
    """Counts of one building or, summed with ``+``, of a split."""
    corner_tp: int = 0
    corner_pred: int = 0
    corner_gt: int = 0
    offset_sum_m: float = 0.0
    edge_tp: int = 0
    edge_pred: int = 0
    edge_gt: int = 0
    wed_sum: float = 0.0
    n_buildings: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(*(a + b for a, b in zip(astuple(self), astuple(other))))

    def metrics(self) -> dict[str, float]:
        """WED (mean per building), ACO (metres; NaN without matches), CP, CR, CF1, EP, ER, EF1."""
        def ratio(a, b):
            return a / b if b else 0.0

        def f1(p, r):
            return 2.0 * p * r / (p + r) if p + r > 0 else 0.0

        cp, cr = ratio(self.corner_tp, self.corner_pred), ratio(self.corner_tp, self.corner_gt)
        ep, er = ratio(self.edge_tp, self.edge_pred), ratio(self.edge_tp, self.edge_gt)
        aco = self.offset_sum_m / self.corner_tp if self.corner_tp else float("nan")
        return {"WED": ratio(self.wed_sum, self.n_buildings), "ACO": aco, "CP": cp, "CR": cr, "CF1": f1(cp, cr),
                "EP": ep, "ER": er, "EF1": f1(ep, er)}


def segment_hausdorff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) symmetric Hausdorff distances between segments (n, 2, 3), each sampled at
    LINE_SAMPLES evenly spaced points including its endpoints."""
    w = np.linspace(0.0, 1.0, LINE_SAMPLES)[None, :, None]
    sa = a[:, :1] + w * (a[:, 1:] - a[:, :1])                    # (n, S, 3)
    sb = b[:, :1] + w * (b[:, 1:] - b[:, :1])                    # (m, S, 3)
    d = cdist(sa.reshape(-1, 3), sb.reshape(-1, 3)).reshape(len(a), LINE_SAMPLES, len(b), LINE_SAMPLES)
    return np.maximum(d.min(axis=3).max(axis=1), d.min(axis=1).max(axis=2))


def _missing_rows(rows: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Distinct rows of ``rows`` (lexicographically sorted) that are not rows of ``known``."""
    distinct = np.unique(rows, axis=0)
    seen = (distinct[:, None, :] == known[None, :, :]).all(axis=2).any(axis=1)
    return distinct[~seen]


def _hungarian_hits(dist: np.ndarray) -> np.ndarray:
    """Distances of the minimum-cost one-to-one pairs that are at most MATCH_RADIUS."""
    r, c = linear_sum_assignment(dist)
    d = dist[r, c]
    return d[d <= MATCH_RADIUS]


def _wed_structure_length(gt_v: np.ndarray, gt_e: np.ndarray) -> float:
    """Ground-truth edge length that the public WED charges when it compares the ground truth with
    itself: edges whose first-occurrence vertex pair is not a stored row (see the module docstring)."""
    first = (gt_v[:, None, :] == gt_v[None, :, :]).all(axis=2).argmax(axis=1)  # first equal row
    pairs = np.unique(np.sort(first[gt_e], axis=1), axis=0)
    stored = (pairs[:, None, :] == gt_e[None, :, :]).all(axis=2)             # (pairs, rows)
    in_gt = stored.any(axis=1)
    remaining = ~stored[in_gt].any(axis=0)                                    # rows not removed

    def length(e):
        return np.linalg.norm(gt_v[e[:, 0]] - gt_v[e[:, 1]], axis=1).sum()
    return float(length(pairs[~in_gt]) + length(gt_e[remaining]))


def score_building(pred_v: np.ndarray, pred_e: np.ndarray, gt_v: np.ndarray, gt_e: np.ndarray,
                   centroid: np.ndarray, radius: float) -> Counts:
    """Counts of one building. Vertices in metres (any common frame), edges as vertex index pairs;
    ``centroid`` / ``radius`` from ``roof_frame``. Every predicted vertex counts: the tools drop
    unconnected vertices first (building3d.data.drop_isolated), as the exported submission does."""
    p = (np.asarray(pred_v, dtype=np.float64).reshape(-1, 3) - centroid) / radius
    g = (np.asarray(gt_v, dtype=np.float64).reshape(-1, 3) - centroid) / radius
    pe = np.asarray(pred_e, dtype=np.int64).reshape(-1, 2)
    ge = np.asarray(gt_e, dtype=np.int64).reshape(-1, 2)
    if len(ge) == 0:
        raise ValueError("the metrics need ground-truth edges")
    counts = Counts(corner_pred=len(p), corner_gt=len(g), edge_pred=len(pe), edge_gt=len(ge),
                             n_buildings=1)
    if len(pe) == 0:  # empty model: direct corner matching, no edge counts, WED 1
        hits = _hungarian_hits(cdist(p, g))
        counts.corner_tp, counts.offset_sum_m = len(hits), float(hits.sum()) * radius
        counts.wed_sum = 1.0
        return counts

    dist = segment_hausdorff(p[pe], g[ge])
    r, c = linear_sum_assignment(dist)
    hit = dist[r, c] <= MATCH_RADIUS
    tp_p = np.unique(p[pe[r[hit]]].reshape(-1, 3), axis=0)   # distinct endpoints of the matched edges
    tp_g = np.unique(g[ge[c[hit]]].reshape(-1, 3), axis=0)
    first_pass = cdist(tp_p, tp_g).min(axis=1).sum() if len(tp_p) else 0.0
    second = _hungarian_hits(cdist(_missing_rows(p, tp_p), _missing_rows(g, tp_g)))
    offsets = float(first_pass + second.sum())
    counts.corner_tp = len(tp_p) + len(second)
    counts.offset_sum_m = offsets * radius
    counts.edge_tp = int(hit.sum())
    gt_length = np.linalg.norm(g[ge[:, 0]] - g[ge[:, 1]], axis=1).sum()
    counts.wed_sum = (offsets + _wed_structure_length(g, ge)) / gt_length
    return counts


def format_metrics(m: dict[str, float]) -> str:
    """Header and value line of a metrics dict, aligned."""
    return "  " + "".join(f"{k:>8}" for k in m) + "\n  " + "".join(f"{v:8.4f}" for v in m.values())
