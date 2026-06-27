"""Phase-5 tests (synthetic): calibration math + figure plumbing.

These pin the calibration metric semantics on hand-built probability/outcome
arrays — no real data, no model fitting (the real probability re-emission is
covered by the Phase-3/4 plumbing and the real run). We check:
  * a perfectly calibrated source has ~zero ECE and the diagonal reliability curve;
  * a confidently-wrong source has high ECE and Brier near 1;
  * Brier matches its closed form on a tiny example;
  * reliability binning returns one row per non-empty bin, predicted in [0,1];
  * the figures write to disk for both the calibration and downstream modules.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.eval.calibration import (
    brier_score,
    expected_calibration_error,
    plot_calibration,
    reliability_curve,
)


def _calibrated(n: int = 20_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """P(buy) uniform on [0,1]; outcome drawn buy with probability == P(buy)."""
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    y = (rng.random(n) < p).astype(np.float64)
    return p, y


# --- ECE -------------------------------------------------------------------


def test_ece_near_zero_for_calibrated_source():
    p, y = _calibrated()
    assert expected_calibration_error(p, y, n_bins=12) < 0.02


def test_ece_large_for_confidently_wrong_source():
    # always predicts P(buy)=0.99 but every trade is a sell (y=0): gap ~0.99
    p = np.full(1000, 0.99)
    y = np.zeros(1000)
    assert expected_calibration_error(p, y, n_bins=12) > 0.9


# --- Brier -----------------------------------------------------------------


def test_brier_closed_form():
    p = np.array([0.8, 0.2, 0.6])
    y = np.array([1.0, 0.0, 1.0])
    expected = float(np.mean([(0.8 - 1) ** 2, (0.2 - 0) ** 2, (0.6 - 1) ** 2]))
    assert abs(brier_score(p, y) - expected) < 1e-12


def test_brier_perfect_is_zero_worst_is_one():
    perfect_p = np.array([1.0, 0.0, 1.0])
    perfect_y = np.array([1.0, 0.0, 1.0])
    assert brier_score(perfect_p, perfect_y) < 1e-12
    worst_p = np.array([0.0, 1.0])
    worst_y = np.array([1.0, 0.0])
    assert abs(brier_score(worst_p, worst_y) - 1.0) < 1e-12


# --- reliability curve -----------------------------------------------------


def test_reliability_curve_shape_and_ranges():
    p, y = _calibrated(seed=1)
    curve = reliability_curve(p, y, n_bins=10)
    assert len(curve["mean_pred"]) == len(curve["emp_freq"]) == len(curve["count"])
    assert curve["count"].sum() == len(p)  # every trade lands in exactly one bin
    assert (curve["mean_pred"] >= 0).all() and (curve["mean_pred"] <= 1).all()
    assert (curve["emp_freq"] >= 0).all() and (curve["emp_freq"] <= 1).all()


def test_reliability_curve_calibrated_is_near_diagonal():
    p, y = _calibrated(seed=2)
    curve = reliability_curve(p, y, n_bins=10)
    # mean predicted ~ empirical frequency in every populated bin
    assert np.max(np.abs(curve["mean_pred"] - curve["emp_freq"])) < 0.05


def test_reliability_handles_probability_one_edge():
    # p == 1.0 must fold into the last bin, not overflow to a new index
    p = np.array([1.0, 1.0, 0.99])
    y = np.array([1.0, 1.0, 1.0])
    curve = reliability_curve(p, y, n_bins=10)
    assert curve["count"].sum() == 3


# --- figures ---------------------------------------------------------------


def test_plot_calibration_writes_file(tmp_path: Path):
    p, y = _calibrated(seed=3)
    curves = {m: reliability_curve(p, y, n_bins=10) for m in ("gbt", "cnn")}
    scores = {
        m: {"ece": expected_calibration_error(p, y, 10), "brier": brier_score(p, y)}
        for m in ("gbt", "cnn")
    }
    out = tmp_path / "calibration.png"
    plot_calibration(curves, scores, out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_downstream_writes_file(tmp_path: Path):
    from src.eval.plot_downstream import plot_recovery

    def _payload(p_tr, p_gbt, p_cnn, n):
        return {
            "n_markets": n,
            "recovery": {
                "corrected_tr": {"pearson": p_tr, "mae": 1 - p_tr},
                "gbt": {"pearson": p_gbt, "mae": 1 - p_gbt},
                "cnn": {"pearson": p_cnn, "mae": 1 - p_cnn},
            },
        }

    vpin = _payload(0.67, 0.73, 0.78, 751)
    ofi = _payload(0.27, 0.68, 0.47, 1774)
    out = tmp_path / "downstream_recovery.png"
    plot_recovery(vpin, ofi, out)
    assert out.exists() and out.stat().st_size > 0
