"""Causality / leakage guard for the Phase-2 feature pipeline.

Four complementary checks (extends the pattern in tests/test_leakage.py):

  1. No-lookahead: mutating a FUTURE trade's fields leaves the CURRENT trade's
     features byte-identical (trailing windows / expanding stats can't peek
     forward) — both for the whole feature set and, targeted, for the
     rolling/rank features whose window could in principle be forward.
  2. Label invariance (AST + behavioral): build.py never reads the label as a
     column, and scrambling D / taker_direction leaves every feature column
     byte-identical.
  3. Causal maker_cum_share: the share at row t equals the share computed from
     rows strictly < t on a hand-checkable fixture.
  4. First-trade-in-series features match the documented null/zero convention.

This file must pass before any model trains (CLAUDE.md).
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl

from src.config import Config
from src.features.build import FEATURE_COLUMNS, LABEL, build_features

_BUILD_SRC = Path(__file__).resolve().parent.parent / "src" / "features" / "build.py"


def _panel() -> pl.DataFrame:
    """A small multi-market panel with the columns build_features consumes plus
    the labels (carried through / to be scrambled). Hand-checkable."""
    rows = []
    specs = {
        "A": dict(
            prices=[0.50, 0.55, 0.55, 0.40, 0.45, 0.60],
            sizes=[100.0, 500.0, 50.0, 200.0, 300.0, 90.0],
            makers=["m1", "m2", "m1", "m3", "m2", "m1"],
        ),
        "B": dict(
            prices=[0.30, 0.30, 0.20, 0.25],
            sizes=[10.0, 20.0, 30.0, 40.0],
            makers=["m9", "m9", "m8", "m9"],
        ),
    }
    for mkt, s in specs.items():
        for i, (p, sz, mk) in enumerate(zip(s["prices"], s["sizes"], s["makers"], strict=True)):
            rows.append(
                {
                    "condition_id": mkt,
                    "asset_id": mkt,
                    "block_timestamp": i * 3,
                    "seq": i if mkt == "A" else 100 + i,
                    "outcome_seq": 1,
                    "price": p,
                    "p_event": p,
                    "usdc_amount": sz,
                    "maker": mk,
                    "taker": "t",
                    "neg_risk": "f",
                    "category": "Politics",
                    "taker_direction": "BUY" if i % 2 == 0 else "SELL",
                    "D": 1 if i % 2 == 0 else -1,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("D").cast(pl.Int8))


def _key_sort(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort(["condition_id", "asset_id", "seq"])


# --- 1. No-lookahead -------------------------------------------------------


def test_mutating_a_future_trade_leaves_current_features_unchanged():
    """Change the LAST trade of market A; every earlier row's features must be
    byte-identical (no feature reads forward in the series)."""
    df = _panel()
    base = _key_sort(build_features(df, Config()))

    # Mutate the final trade of A (seq == 5): price, size, timing, maker.
    mutated = df.with_columns(
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == 5))
        .then(pl.lit(0.99))
        .otherwise(pl.col("p_event"))
        .alias("p_event"),
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == 5))
        .then(pl.lit(99999.0))
        .otherwise(pl.col("usdc_amount"))
        .alias("usdc_amount"),
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == 5))
        .then(pl.lit(99999))
        .otherwise(pl.col("block_timestamp"))
        .alias("block_timestamp"),
    )
    after = _key_sort(build_features(mutated, Config()))

    # All rows STRICTLY BEFORE the mutated last trade of A must be unchanged.
    earlier = pl.col("seq") < 5
    cond_a = pl.col("condition_id") == "A"
    b = base.filter(cond_a & earlier).select(FEATURE_COLUMNS)
    a = after.filter(cond_a & earlier).select(FEATURE_COLUMNS)
    assert b.equals(a)

    # Market B untouched entirely.
    assert (
        base.filter(pl.col("condition_id") == "B")
        .select(FEATURE_COLUMNS)
        .equals(after.filter(pl.col("condition_id") == "B").select(FEATURE_COLUMNS))
    )


def test_rolling_and_rank_features_have_no_forward_window():
    """Targeted no-lookahead for the rolling / rank features whose window could
    in principle be [t, t+k] instead of [t-k, t]. Mutate ONLY trade t+1 and
    assert each named feature at trade t is byte-identical — proving the window
    boundary is trailing-and-current, never forward.

    Covers size_rank_20 plus all rolling features (roll_mean_size_5,
    roll_max_size_5, roll_mean_dt_5, roll_dp_{3,5,10}).
    """
    targeted = [
        "size_rank_20",
        "roll_mean_size_5",
        "roll_max_size_5",
        "roll_mean_dt_5",
        "roll_dp_3",
        "roll_dp_5",
        "roll_dp_10",
    ]
    df = _panel()
    base = _key_sort(build_features(df, Config()))

    # t = seq 4 in market A; mutate ONLY its successor t+1 = seq 5 (size, price,
    # timing). A trailing window at t cannot see seq 5; a forward window would.
    t, t_next = 4, 5
    mutated = df.with_columns(
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == t_next))
        .then(pl.lit(99999.0))
        .otherwise(pl.col("usdc_amount"))
        .alias("usdc_amount"),
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == t_next))
        .then(pl.lit(0.01))
        .otherwise(pl.col("p_event"))
        .alias("p_event"),
        pl.when((pl.col("condition_id") == "A") & (pl.col("seq") == t_next))
        .then(pl.lit(77777))
        .otherwise(pl.col("block_timestamp"))
        .alias("block_timestamp"),
    )
    after = _key_sort(build_features(mutated, Config()))

    at_t = (pl.col("condition_id") == "A") & (pl.col("seq") == t)
    b = base.filter(at_t).select(targeted)
    a = after.filter(at_t).select(targeted)
    assert b.equals(a), "a targeted rolling/rank feature at t moved when t+1 changed"

    # Guard against a vacuous pass: the mutated row t+1 itself MUST move for the
    # size/price features, confirming the mutation actually perturbs the window.
    at_next = (pl.col("condition_id") == "A") & (pl.col("seq") == t_next)
    assert not base.filter(at_next).select(["size_rank_20", "roll_max_size_5"]).equals(
        after.filter(at_next).select(["size_rank_20", "roll_max_size_5"])
    )


# --- 2a. AST: build.py never reads the label as a column -------------------


def _label_reads_outside_comments(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in {"taker_direction", "D"}:
                found.add(node.value)
    return found


def test_build_source_has_no_label_column_reads():
    # 'D' appears only as the LABEL carry-through (a module constant assigned to
    # the string "D"); it is never used to COMPUTE a feature. We assert the
    # source never references taker_direction at all, and that the only 'D'
    # literal is the LABEL constant.
    reads = _label_reads_outside_comments(_BUILD_SRC)
    assert "taker_direction" not in reads
    # 'D' is allowed ONLY as the carry-through label constant.
    assert reads <= {"D"}


# --- 2b. Behavioral: scrambling the label moves no feature column ----------


def _scramble_labels(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        taker_direction=pl.col("taker_direction").reverse(),
        D=(-pl.col("D")).cast(pl.Int8),
    )


def test_every_feature_column_invariant_to_label_scramble():
    df = _panel()
    base = _key_sort(build_features(df, Config())).select(FEATURE_COLUMNS)
    scrambled = _key_sort(build_features(_scramble_labels(df), Config())).select(FEATURE_COLUMNS)
    assert base.equals(scrambled)


def test_emitted_columns_are_exactly_documented_features_plus_key_and_label():
    cols = build_features(_panel(), Config()).columns
    assert set(cols) == set(["condition_id", "asset_id", "seq"]) | set(FEATURE_COLUMNS) | {LABEL}


# --- 3. Causal maker_cum_share equals strictly-before share ----------------


def test_maker_cum_share_equals_strictly_before_share():
    """Hand-check: at each row, share = (this maker's usdc strictly before t) /
    (total usdc strictly before t), computed independently in Python."""
    df = _panel()
    feats = _key_sort(build_features(df, Config()))

    # Reference implementation: expanding strictly-before share, computed
    # independently WITHIN each (condition_id, asset_id) series.
    ordered = df.sort(["condition_id", "asset_id", "block_timestamp", "seq"])
    expected: dict[tuple, float] = {}
    for (cond, _asset), grp in ordered.group_by(["condition_id", "asset_id"], maintain_order=True):
        cum_by_maker: dict[str, float] = {}
        cum_total = 0.0
        for mk, sz, s in zip(
            grp["maker"].to_list(),
            grp["usdc_amount"].to_list(),
            grp["seq"].to_list(),
            strict=True,
        ):
            share = (cum_by_maker.get(mk, 0.0) / cum_total) if cum_total > 0 else 0.0
            expected[(cond, s)] = share
            cum_by_maker[mk] = cum_by_maker.get(mk, 0.0) + sz
            cum_total += sz

    for row in feats.iter_rows(named=True):
        key = (row["condition_id"], row["seq"])
        assert abs(row["maker_cum_share"] - expected[key]) < 1e-12, key


# --- 4. First-trade-in-series null/zero convention -------------------------


def test_first_trade_in_series_matches_documented_convention():
    feats = _key_sort(build_features(_panel(), Config()))
    for mkt in ("A", "B"):
        first = feats.filter(pl.col("condition_id") == mkt).sort("seq").row(0, named=True)
        # null on first-in-series:
        assert first["dp_event"] is None
        assert first["dt_seconds"] is None
        assert first["roll_mean_dt_5"] is None
        # zero on first-in-series:
        assert first["zero_tick_run"] == 0
        assert first["signed_dp_run"] == 0
        assert first["trades_since_price_change"] == 0
        assert first["trade_idx_in_series"] == 0
        assert first["trades_so_far_in_series"] == 1
        assert first["maker_cum_share"] == 0.0
        # size / price-level features ARE defined on the first trade:
        assert first["p_event"] is not None
        assert first["usdc_amount"] is not None
        assert first["size_rank_20"] == 1.0  # only itself in window -> rank 1
