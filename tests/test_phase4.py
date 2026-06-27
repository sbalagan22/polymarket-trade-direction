"""Phase-4 downstream tests (synthetic): VPIN, OFI, and recovery evaluation.

These exercise the metric math and the recovery contract on hand-built frames —
no real data, no model fitting. The Phase-4 runner that wires real predictions is
covered by the Phase-3 plumbing tests plus the real run; here we pin the
downstream metric semantics:
  * VPIN bucketing is equal-volume, per market, drops the partial final bucket;
  * a market with perfectly one-sided flow has order-imbalance 1.0;
  * ground-truth recovery is perfect when a source equals ground truth, and
    degrades as a source flips signs;
  * OFI = sum(D * usdc) and is sign-sensitive to the direction source;
  * recovery is aggregated at the market level (one value per market).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl

from src.config import Config
from src.downstream.evaluate_downstream import recovery_metrics, summarize
from src.downstream.ofi import ofi_all_sources, ofi_per_market
from src.downstream.vpin import bucket_imbalances, vpin_all_sources, vpin_per_market


def _frame(n_markets: int = 8, per_market: int = 200, seed: int = 0) -> pl.DataFrame:
    """Synthetic test-set frame with the columns the downstream metrics need and
    four direction columns. ground_truth carries a real per-market signed tilt;
    gbt copies it with small noise; corrected_tr is noisier; cnn between them."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_markets):
        tilt = 0.8 if m % 2 == 0 else -0.6  # P(D=+1) skew differs by market
        p_buy = 0.5 + 0.5 * tilt
        for i in range(per_market):
            d_true = 1 if rng.random() < p_buy else -1
            # classified sources: copy truth, then flip with source-specific rate
            d_gbt = d_true if rng.random() > 0.10 else -d_true
            d_cnn = d_true if rng.random() > 0.18 else -d_true
            d_ctr = d_true if rng.random() > 0.40 else -d_true
            rows.append(
                {
                    "condition_id": f"m{m}",
                    "asset_id": f"a{m}",
                    "seq": m * per_market + i,
                    "block_timestamp": 1_000_000 + i,
                    "usdc_amount": float(rng.integers(50, 200)),
                    "p_event": float(p_buy),
                    "D_ground_truth": d_true,
                    "D_gbt": d_gbt,
                    "D_cnn": d_cnn,
                    "D_corrected_tr": d_ctr,
                }
            )
    return pl.DataFrame(rows)


_DIR_COLS = {
    "ground_truth": "D_ground_truth",
    "corrected_tr": "D_corrected_tr",
    "gbt": "D_gbt",
    "cnn": "D_cnn",
}


# --- VPIN -----------------------------------------------------------------


def test_vpin_one_sided_market_has_imbalance_one():
    # every trade is a BUY -> each bucket's |buy-sell|/total == 1.0
    df = pl.DataFrame(
        {
            "condition_id": ["m0"] * 20,
            "asset_id": ["a0"] * 20,
            "seq": list(range(20)),
            "block_timestamp": list(range(20)),
            "usdc_amount": [100.0] * 20,
            "D_ground_truth": [1] * 20,
        }
    )
    cfg = replace(Config(), vpin_bucket_usdc=300.0, vpin_n_buckets=2)
    per_bucket = bucket_imbalances(df, "D_ground_truth", cfg)
    assert np.allclose(per_bucket["oi"].to_numpy(), 1.0)
    vp = vpin_per_market(df, "D_ground_truth", cfg)
    assert vp.height == 1
    assert abs(vp["vpin"][0] - 1.0) < 1e-9


def test_vpin_balanced_market_has_low_imbalance():
    # strictly alternating buy/sell within each bucket -> near-zero imbalance
    n = 60
    df = pl.DataFrame(
        {
            "condition_id": ["m0"] * n,
            "asset_id": ["a0"] * n,
            "seq": list(range(n)),
            "block_timestamp": list(range(n)),
            "usdc_amount": [100.0] * n,
            "D_ground_truth": [1 if i % 2 == 0 else -1 for i in range(n)],
        }
    )
    cfg = replace(Config(), vpin_bucket_usdc=400.0, vpin_n_buckets=2)
    vp = vpin_per_market(df, "D_ground_truth", cfg)
    assert vp["vpin"][0] < 0.2


def test_vpin_drops_partial_final_bucket_and_short_markets():
    cfg = replace(Config(), vpin_bucket_usdc=300.0, vpin_n_buckets=5)
    df = _frame(n_markets=2, per_market=8, seed=1)  # too few buckets -> dropped
    vp = vpin_per_market(df, "D_ground_truth", cfg)
    assert vp.height == 0  # no market has >= 5 full buckets at this bucket size


def test_vpin_all_sources_shares_market_set():
    cfg = replace(Config(), vpin_bucket_usdc=500.0, vpin_n_buckets=3)
    df = _frame(seed=2)
    wide = vpin_all_sources(df, _DIR_COLS, cfg)
    for s in _DIR_COLS:
        assert f"vpin_{s}" in wide.columns
    assert wide.height > 0


# --- OFI ------------------------------------------------------------------


def test_ofi_equals_signed_dollar_sum():
    df = pl.DataFrame(
        {
            "condition_id": ["m0", "m0", "m0"],
            "asset_id": ["a0"] * 3,
            "seq": [0, 1, 2],
            "block_timestamp": [0, 1, 2],
            "usdc_amount": [100.0, 50.0, 30.0],
            "D_ground_truth": [1, -1, 1],
        }
    )
    out = ofi_per_market(df, "D_ground_truth")
    assert abs(out["ofi"][0] - (100.0 - 50.0 + 30.0)) < 1e-9
    assert abs(out["ofi_norm"][0] - (80.0 / 180.0)) < 1e-9


def test_ofi_flips_sign_with_direction_source():
    df = _frame(n_markets=4, per_market=50, seed=3)
    truth = ofi_per_market(df, "D_ground_truth")
    flipped = df.with_columns(D_flip=-pl.col("D_ground_truth"))
    flip = ofi_per_market(flipped, "D_flip")
    assert np.allclose(truth["ofi"].to_numpy(), -flip["ofi"].to_numpy())


def test_ofi_all_sources_has_per_source_columns():
    df = _frame(seed=4)
    wide = ofi_all_sources(df, _DIR_COLS)
    for s in _DIR_COLS:
        assert f"ofi_{s}" in wide.columns and f"ofi_norm_{s}" in wide.columns


# --- Recovery -------------------------------------------------------------


def test_recovery_is_perfect_when_source_equals_truth():
    df = _frame(seed=5)
    wide = ofi_all_sources(df, _DIR_COLS)
    # add a column identical to truth and score it
    wide2 = wide.with_columns(ofi_norm_copy=pl.col("ofi_norm_ground_truth"))
    stats = recovery_metrics(wide2, "ofi_norm_ground_truth", {"copy": "ofi_norm_copy"})
    assert abs(stats["copy"]["pearson"] - 1.0) < 1e-9
    assert stats["copy"]["mae"] < 1e-9
    assert abs(stats["copy"]["bias"]) < 1e-9


def test_recovery_ranks_better_source_higher():
    # gbt (10% flip) should recover ground-truth OFI better than corrected_tr (40%)
    df = _frame(n_markets=12, per_market=300, seed=6)
    wide = ofi_all_sources(df, _DIR_COLS)
    stats = recovery_metrics(
        wide,
        "ofi_norm_ground_truth",
        {"corrected_tr": "ofi_norm_corrected_tr", "gbt": "ofi_norm_gbt", "cnn": "ofi_norm_cnn"},
    )
    assert stats["gbt"]["pearson"] > stats["corrected_tr"]["pearson"]
    assert stats["gbt"]["mae"] < stats["corrected_tr"]["mae"]


def test_recovery_is_market_level_one_row_per_market():
    df = _frame(n_markets=10, per_market=100, seed=7)
    wide = ofi_all_sources(df, _DIR_COLS)
    assert wide.height == 10  # one row per market, not per trade
    stats = recovery_metrics(wide, "ofi_norm_ground_truth", {"gbt": "ofi_norm_gbt"})
    assert stats["gbt"]["n_markets"] == 10


def test_summarize_emits_one_row_per_source():
    df = _frame(seed=8)
    wide = ofi_all_sources(df, _DIR_COLS)
    stats = recovery_metrics(
        wide,
        "ofi_norm_ground_truth",
        {"corrected_tr": "ofi_norm_corrected_tr", "gbt": "ofi_norm_gbt"},
    )
    tbl = summarize(stats, "ofi")
    assert set(tbl["source"].to_list()) == {"corrected_tr", "gbt"}
    assert tbl.height == 2
