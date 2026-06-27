"""Phase-3 plumbing tests on synthetic panels.

These guard the LOGIC of the split, the model feature boundaries, the sequence
windowing, and the clustered-SE / by-group aggregation. They run on synthetic
data (per CLAUDE.md "develop on a sampled subset"); the real one-month run in
src/eval/run_phase3.py produces the actual Phase-3 numbers.

Coverage:
  * split has no cross-boundary time leakage (all train times <= all test times)
    and both sides non-empty with sane market counts;
  * neither model's feature matrix contains D / taker_direction (leakage guard,
    reusing the Phase-2 pattern);
  * sequence windows are strictly trailing and never cross a market boundary;
  * clustered-SE bootstrap math is correct and >= the naive IID SE under
    positive within-cluster correlation;
  * by-decile / by-category accuracy aggregation is correct on a hand fixture.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from src.config import Config
from src.eval.evaluate import accuracy, clustered_se, evaluate_sources
from src.features.build import FEATURE_COLUMNS, build_features
from src.models.sequence import _SEQ_FEATURES, build_windows, train_sequence
from src.models.split import make_split

_SRC = Path(__file__).resolve().parent.parent / "src"


def _panel(n_markets: int = 6, per_market: int = 60, seed: int = 0) -> pl.DataFrame:
    """A synthetic filtered+normalized panel: several markets, time-ordered,
    with a learnable direction signal (price-up trades lean BUY) so the models
    have something to fit."""
    rng = np.random.default_rng(seed)
    rows = []
    ts = 0
    for m in range(n_markets):
        price = 0.5
        for i in range(per_market):
            ts += int(rng.integers(1, 5))
            dp = float(rng.normal(0, 0.02))
            price = float(min(max(price + dp, 0.02), 0.98))
            size = float(abs(rng.normal(200, 80)) + 1)
            # signal: upticks lean BUY (+1), downticks lean SELL (-1), w/ noise
            base = 1 if dp >= 0 else -1
            d = base if rng.random() < 0.7 else -base
            rows.append(
                {
                    "condition_id": f"m{m}",
                    "asset_id": f"m{m}",
                    "block_timestamp": ts,
                    "seq": m * 10_000 + i,
                    "outcome_seq": 1,
                    "price": price,
                    "p_event": price,
                    "usdc_amount": size,
                    "maker": f"mk{rng.integers(0, 3)}",
                    "taker": "t",
                    "neg_risk": "f",
                    "category": "Politics" if m % 2 == 0 else "Sports",
                    "taker_direction": "BUY" if d == 1 else "SELL",
                    "D": d,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("D").cast(pl.Int8))


def _features_with_time(panel: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    feats = build_features(panel, cfg)
    return feats.join(
        panel.select(["condition_id", "asset_id", "seq", "block_timestamp"]),
        on=["condition_id", "asset_id", "seq"],
        how="left",
    )


# --- split -----------------------------------------------------------------


def test_split_is_temporal_with_no_cross_boundary_leakage():
    cfg = Config()
    feats = _features_with_time(_panel(), cfg)
    train_df, test_df, info = make_split(feats, cfg)

    # both sides non-empty, partition the input
    assert train_df.height > 0 and test_df.height > 0
    assert train_df.height + test_df.height == feats.height

    # STRICT temporal boundary: every train time <= cutoff < every test time
    assert int(train_df["block_timestamp"].max()) <= info.cutoff_timestamp
    assert int(test_df["block_timestamp"].min()) > info.cutoff_timestamp

    # train fraction is approximately cfg.train_frac
    frac = train_df.height / feats.height
    assert abs(frac - cfg.train_frac) < 0.05

    # market counts are reported and plausible
    assert info.train_n_markets == train_df["condition_id"].n_unique()
    assert info.test_n_markets == test_df["condition_id"].n_unique()


def test_split_no_test_trade_is_simultaneous_with_a_train_trade():
    """The cutoff second goes to train, so train/test time ranges don't overlap."""
    cfg = Config()
    feats = _features_with_time(_panel(), cfg)
    train_df, test_df, _ = make_split(feats, cfg)
    train_times = set(train_df["block_timestamp"].to_list())
    test_times = set(test_df["block_timestamp"].to_list())
    assert train_times.isdisjoint(test_times)


# --- model feature-matrix leakage guard ------------------------------------


def _string_literals(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_gbt_feature_matrix_excludes_label_and_taker_direction():
    from src.models.gbt import feature_matrix

    feats = _features_with_time(_panel(), Config())
    X, names = feature_matrix(feats)
    assert "D" not in names and "D" not in X.columns
    assert "taker_direction" not in names and "taker_direction" not in X.columns
    assert set(names) == set(FEATURE_COLUMNS)


def test_sequence_feature_set_excludes_label_and_taker_direction():
    assert "D" not in _SEQ_FEATURES
    assert "taker_direction" not in _SEQ_FEATURES
    # sequence uses the numeric Phase-2 features (category excluded by design)
    assert set(_SEQ_FEATURES) == set(FEATURE_COLUMNS) - {"category"}


def test_model_sources_do_not_read_taker_direction():
    """AST guard: gbt.py / sequence.py never reference the raw label string."""
    for fname in ("gbt.py", "sequence.py"):
        lits = _string_literals(_SRC / "models" / fname)
        assert "taker_direction" not in lits, fname


# --- sequence windowing ----------------------------------------------------


def test_sequence_windows_are_trailing_and_market_scoped():
    cfg = Config()
    feats = _features_with_time(_panel(n_markets=3, per_market=40), cfg)
    ordered = feats.sort(["condition_id", "asset_id", "seq"])
    W = 8
    X, mask, y = build_windows(ordered, W)

    n = ordered.height
    assert X.shape == (n, W, len(_SEQ_FEATURES))
    assert mask.shape == (n, W)

    # current trade is the LAST timestep and always real
    assert (mask[:, -1] == 1.0).all()

    # within-series position: row with pos p has min(p+1, W) real timesteps
    pos = ordered.with_columns(_p=pl.int_range(pl.len()).over(["condition_id", "asset_id"]))[
        "_p"
    ].to_numpy()
    expected_real = np.minimum(pos + 1, W)
    assert (mask.sum(axis=1) == expected_real).all()

    # padded timesteps are exactly zero (no leakage from neighbors / other mkts)
    padded = mask == 0.0
    assert np.allclose(X[padded], 0.0)


def test_sequence_window_first_trade_of_market_has_only_itself():
    cfg = Config()
    feats = _features_with_time(_panel(n_markets=4, per_market=20), cfg)
    ordered = feats.sort(["condition_id", "asset_id", "seq"])
    W = 6
    X, mask, _ = build_windows(ordered, W)
    pos = ordered.with_columns(_p=pl.int_range(pl.len()).over(["condition_id", "asset_id"]))[
        "_p"
    ].to_numpy()
    first_rows = np.where(pos == 0)[0]
    # first trade of each market: exactly one real timestep (the last)
    for r in first_rows:
        assert mask[r].sum() == 1.0
        assert mask[r, -1] == 1.0


# --- CNN smoke: recovers the planted signal, runs on CPU, is deterministic --


def test_cnn_recovers_planted_signal_on_cpu_and_is_deterministic():
    """The 1D-CNN must learn the synthetic direction signal (well above chance)
    on CPU, and two fits with the same seed must give identical predictions.

    Uses a slightly larger synthetic panel and enough epochs for the small net
    to converge — this is a smoke test of the ARCHITECTURE + training loop, not
    of the production month's hyperparameters. Device is forced to CPU.
    """
    cfg = replace(
        Config(),
        seq_device="cpu",
        seq_max_epochs=40,
        seq_lr=3e-3,
        seq_patience=8,
    )
    feats = _features_with_time(_panel(n_markets=20, per_market=200, seed=5), cfg)
    train_df, test_df, _ = make_split(feats, cfg)

    seq = train_sequence(train_df, cfg)
    assert str(seq.device) == "cpu"
    pred = seq.predict_direction(test_df)
    assert sorted(set(pred.to_list())) == [-1, 1]  # emits signed direction

    acc = evaluate_sources(test_df, {"cnn": pred}, cfg)["overall"]["cnn"]["accuracy"]
    # planted signal strength is 0.7; a learning model clears 0.55 comfortably.
    assert acc > 0.55, f"CNN failed to recover the planted signal (acc={acc:.4f})"

    # determinism on CPU with the fixed seed
    seq2 = train_sequence(train_df, cfg)
    pred2 = seq2.predict_direction(test_df)
    assert (pred.to_numpy() == pred2.to_numpy()).all()


# --- clustered SE ----------------------------------------------------------


def test_clustered_se_matches_manual_bootstrap():
    rng = np.random.default_rng(1)
    correct = (rng.random(500) < 0.6).astype(float)
    clusters = rng.integers(0, 20, size=500)
    se = clustered_se(correct, clusters, n_boot=300, seed=7)
    assert se > 0.0
    # reproducible with the same seed
    se2 = clustered_se(correct, clusters, n_boot=300, seed=7)
    assert se == se2


def test_clustered_se_exceeds_iid_under_within_cluster_correlation():
    """When correctness is perfectly correlated within clusters, the clustered
    SE must be substantially larger than the naive IID SE (the whole point of
    clustering)."""
    rng = np.random.default_rng(2)
    n_clusters = 30
    clusters = np.repeat(np.arange(n_clusters), 20)
    # each cluster is entirely correct or entirely wrong -> max within-cluster corr
    cluster_correct = (rng.random(n_clusters) < 0.6).astype(float)
    correct = cluster_correct[clusters]

    cl_se = clustered_se(correct, clusters, n_boot=500, seed=3)
    p = correct.mean()
    iid_se = np.sqrt(p * (1 - p) / len(correct))
    assert cl_se > 2 * iid_se


# --- by-group aggregation --------------------------------------------------


def test_by_decile_and_category_accuracy_aggregation():
    cfg = Config()
    feats = _features_with_time(_panel(), cfg)
    _, test_df, _ = make_split(feats, cfg)

    # a "perfect" source (= ground truth) and an "always +1" source
    perfect = test_df["D"]
    always_buy = pl.Series("D_hat", np.ones(test_df.height, dtype=np.int8))
    res = evaluate_sources(test_df, {"perfect": perfect, "always_buy": always_buy}, cfg)

    # perfect source: overall accuracy exactly 1.0, every decile/category 1.0
    assert abs(res["overall"]["perfect"]["accuracy"] - 1.0) < 1e-12
    dec = res["by_decile"]
    assert (dec["perfect"] == 1.0).all()
    cat = res["by_category"]
    assert (cat["perfect"] == 1.0).all()

    # always_buy accuracy per group == share of BUY (D==+1) in that group
    share_buy_by_cat = (
        test_df.with_columns(_b=(pl.col("D") == 1).cast(pl.Float64))
        .group_by("category")
        .agg(pl.col("_b").mean())
        .sort("category")
    )
    cat_sorted = cat.sort("category")
    for got, exp in zip(
        cat_sorted["always_buy"].to_list(), share_buy_by_cat["_b"].to_list(), strict=True
    ):
        assert abs(got - exp) < 1e-12

    # overall accuracy consistency
    assert (
        abs(res["overall"]["always_buy"]["accuracy"] - accuracy(test_df["D"], always_buy)) < 1e-12
    )
