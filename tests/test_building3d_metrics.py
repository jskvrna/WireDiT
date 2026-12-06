"""Building3D metrics (building3d/metrics.py) on hand-built synthetic roofs.

Roof frame centroid 0, radius 1 (normalised = input units) unless stated; the ground truth is a
unit square, 4 corners and 4 sides, total edge length 4; match radius 0.1.
"""
import math

import numpy as np
import pytest

from building3d.metrics import Counts, roof_frame, score_building, segment_hausdorff

SQ_V = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
SQ_E = np.array([[0, 1], [1, 2], [2, 3], [0, 3]])
C0, R1 = np.zeros(3), 1.0


def score(pv, pe, gv=SQ_V, ge=SQ_E, c=C0, r=R1):
    return score_building(np.asarray(pv, float).reshape(-1, 3), np.asarray(pe, int).reshape(-1, 2),
                                    gv, ge, c, r)


def test_roof_frame():
    c, r = roof_frame(np.array([[0.0, 0, 0], [2, 0, 0], [0, 4, 0], [2, 4, 0]]))
    np.testing.assert_allclose(c, [1.0, 2.0, 0.0])
    assert r == pytest.approx(math.sqrt(5.0))


def test_segment_hausdorff():
    a = np.array([[[0.0, 0, 0], [1, 0, 0]]])
    b = np.array([[[0.0, 0.3, 0], [1, 0.3, 0]], [[1.0, 0.3, 0], [0, 0.3, 0]], [[0.0, 0, 0], [2, 0, 0]]])
    np.testing.assert_allclose(segment_hausdorff(a, b), [[0.3, 0.3, 1.0]])


def test_perfect():
    c = score(SQ_V, SQ_E)
    assert c == Counts(4, 4, 4, 0.0, 4, 4, 4, 0.0, 1)
    assert c.metrics() == {"WED": 0.0, "ACO": 0.0, "CP": 1.0, "CR": 1.0, "CF1": 1.0, "EP": 1.0, "ER": 1.0,
                           "EF1": 1.0}


def test_corner_beyond_threshold():
    """Corner 2 lifted by 0.5: its two edges and the corner itself are misses. WED stays 0: the
    public code's WED only charges the offsets of matched corners."""
    pv = SQ_V.copy()
    pv[2, 2] = 0.5
    assert score(pv, SQ_E) == Counts(3, 4, 4, 0.0, 2, 4, 4, 0.0, 1)


def test_unconnected_predicted_corner_is_a_false_positive():
    c = score(np.vstack([SQ_V, [[5.0, 5, 5]]]), SQ_E)
    assert (c.corner_tp, c.corner_pred, c.edge_tp, c.edge_pred) == (4, 5, 4, 4)
    assert c.metrics()["CP"] == pytest.approx(0.8)


def test_edge_between_matched_corners_but_off_every_line():
    """The diagonal joins two true corners but lies on no ground-truth edge."""
    c = score(SQ_V, np.vstack([SQ_E, [[0, 2]]]))
    assert (c.corner_tp, c.edge_tp, c.edge_pred, c.edge_gt) == (4, 4, 5, 4)


def test_edges_without_any_matched_edge():
    """The public code raises here; corners then go through the direct matching only."""
    c = score([[0.0, 0, 0.05], [1, 1, 0.05]], [[0, 1]])
    assert (c.corner_tp, c.corner_pred, c.corner_gt, c.edge_tp, c.edge_pred, c.edge_gt) == (2, 2, 4, 0, 1, 4)
    assert c.offset_sum_m == pytest.approx(0.1) and c.wed_sum == pytest.approx(0.1 / 4)
    # Same building scaled to metres (centroid 10 m away, radius 10 m): same counts, offsets in metres.
    s = score(np.array([[0.0, 0, 0.05], [1, 1, 0.05]]) * 10 + [10, 0, 0], [[0, 1]], SQ_V * 10 + [10, 0, 0], SQ_E,
              np.array([10.0, 0, 0]), 10.0)
    assert (s.corner_tp, s.edge_tp) == (2, 0)
    assert s.metrics()["ACO"] == pytest.approx(0.5) and s.wed_sum == pytest.approx(0.1 / 4)


def test_empty_prediction_and_corners_without_edges():
    c = score(np.zeros((0, 3)), np.zeros((0, 2)))
    assert c == Counts(0, 0, 4, 0.0, 0, 0, 4, 1.0, 1)
    m = c.metrics()
    assert math.isnan(m["ACO"]) and m["WED"] == 1.0 and m["CF1"] == 0.0 and m["EF1"] == 0.0
    assert score(SQ_V, np.zeros((0, 2))) == Counts(4, 4, 4, 0.0, 0, 0, 4, 1.0, 1)


def test_wed_charges_descending_ground_truth_rows_twice():
    """Public-code WED quirk: a ground-truth edge stored as (2, 1) is charged once for the pair and
    once for the unremoved row (length 1 each), so a perfect prediction scores WED 2/4."""
    ge = np.array([[0, 1], [2, 1], [2, 3], [0, 3]])
    assert score(SQ_V, SQ_E, SQ_V, ge).wed_sum == pytest.approx(0.5)


def test_aggregation_and_ground_truth_without_edges():
    total = score(SQ_V, SQ_E) + score(np.zeros((0, 3)), np.zeros((0, 2)))
    m = total.metrics()
    assert m["WED"] == 0.5 and m["CR"] == 0.5 and m["EP"] == 1.0 and m["ER"] == 0.5
    with pytest.raises(ValueError):
        score(SQ_V, SQ_E, SQ_V, np.zeros((0, 2), int))
