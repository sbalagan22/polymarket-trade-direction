"""Causal tape features for the trade-direction classifier (Phase 2).

``build_features(df, cfg)`` takes the filtered + normalized month (one row per
fill, with p_event and the locked ordering keys) and returns a tidy polars
frame, one row per trade, keyed by (condition_id, asset_id, seq), where EVERY
feature uses ONLY the observable tape — price, size, timing, maker/taker
identity — up to and including the current trade. No feature reads the current
or any future trade's ground-truth direction (taker_direction / D). D is carried
through as the LABEL column only and is never an input to any feature.

Causality contract
------------------
All per-series stats are computed in the locked within-market order
(condition_id, asset_id, block_timestamp, seq) established in src/data/load.py —
NEVER re-sorted by price or by the label.

  * trailing-window rolling stats (windows of N) read the current row and the
    N-1 rows before it, never anything after — they cannot peek forward;
  * "current-inclusive" run features (zero-tick run, signed-Δp run) deliberately
    include the current trade's *price* (an observable), never its direction;
  * the maker-concentration share is EXPANDING and STRICTLY-BEFORE within each
    (condition_id, asset_id) series: at row t it uses only earlier trades in the
    same series, so the current trade never contributes to its own maker-share.

Every column emitted here has a row in docs/leakage_audit.md.

Series-start convention
-----------------------
The first trade in a (condition_id, asset_id) series has no predecessor, so
difference / inter-trade-time / run features get documented nulls or zeros:
  * dp_event, dt_seconds                      -> null   (no previous trade)
  * roll_dp_{3,5,10}                          -> null until a window exists
  * zero_tick_run, signed_dp_run             -> 0       (no prior price to tie)
  * trades_since_price_change                -> 0
  * trade_idx_in_series                       -> 0       (0-based position)
  * trades_so_far_in_series                  -> 1       (count incl. current)
Size and price-level features are defined on the first trade (they read only the
current observable tape) and are never null for that reason.
"""

from __future__ import annotations

import polars as pl

from src.config import Config

# Locked within-market order from load.py / tick_rule.py. NEVER sort by price
# or by the label here.
ORDER_KEYS = ["condition_id", "asset_id", "block_timestamp", "seq"]
GROUP_KEYS = ["condition_id", "asset_id"]

# The label column. Carried through untouched; never read by any feature expr.
LABEL = "D"

# Every feature column build_features emits. Used by the leakage tests and the
# audit to assert there are no undocumented columns.
FEATURE_COLUMNS = [
    # price-path
    "p_event",
    "price_level",
    "dp_event",
    "roll_dp_3",
    "roll_dp_5",
    "roll_dp_10",
    # run structure
    "zero_tick_run",
    "signed_dp_run",
    "trades_since_price_change",
    # size
    "usdc_amount",
    "log_usdc_amount",
    "roll_mean_size_5",
    "roll_max_size_5",
    "size_rank_20",
    # timing
    "dt_seconds",
    "roll_mean_dt_5",
    # maker concentration
    "maker_cum_share",
    "maker_is_top",
    # market context
    "neg_risk_flag",
    "category",
    "trade_idx_in_series",
    "trades_so_far_in_series",
]


def _maker_cum_share() -> pl.Expr:
    """Expanding, strictly-before maker volume share WITHIN each market series.

    At row t: (cumulative usdc of THIS row's maker in this series, over trades
    strictly before t) / (cumulative usdc of ALL makers in this series, strictly
    before t).

    Computed per (condition_id, asset_id) like every other feature — NOT over a
    global cross-market order. A global expanding share would make a market's
    feature depend on the volume / arrival time of unrelated markets interleaved
    earlier in the locked order, which is both cross-market lookahead and
    non-robust; the maker-concentration signal is captured per series instead.

    Both numerator and denominator are cum_sum shifted by one within the group so
    the current row's own volume never enters its share — no lookahead, no
    self-inclusion. The first trade of a series (and the first trade of any maker
    in it) divides 0/0 -> 0.0 (no established share yet).
    """
    # this maker's volume accumulated within the series, EXCLUDING the current row
    maker_before = (
        pl.col("usdc_amount")
        .cum_sum()
        .over(GROUP_KEYS + ["maker"])
        .shift(1)
        .over(GROUP_KEYS + ["maker"])
        .fill_null(0.0)
    )
    # all makers' volume accumulated within the series, EXCLUDING the current row
    total_before = (
        pl.col("usdc_amount").cum_sum().over(GROUP_KEYS).shift(1).over(GROUP_KEYS).fill_null(0.0)
    )
    return (
        pl.when(total_before > 0.0)
        .then(maker_before / total_before)
        .otherwise(0.0)
        .alias("maker_cum_share")
    )


def build_features(df: pl.DataFrame, cfg: Config | None = None) -> pl.DataFrame:
    """Build the causal feature frame for one filtered + normalized month.

    Parameters
    ----------
    df : the output of apply_filters -> add_normalized. Must contain the
        ORDER_KEYS, p_event, usdc_amount, maker, neg_risk, category and (for
        carry-through only) the label D.
    cfg : Config; uses cfg.maker_top_share_threshold. Defaults to Config().

    Returns
    -------
    A polars frame, one row per input trade, keyed by (condition_id, asset_id,
    seq), with FEATURE_COLUMNS + the LABEL column. Row order matches the locked
    ORDER_KEYS sort (deterministic); callers join back on the key if needed.
    """
    cfg = cfg or Config()

    # Work in the locked order so every group-wise expanding/rolling op reads the
    # true trade sequence. We do NOT restore input order: the key (condition_id,
    # asset_id, seq) is carried so any later join is unambiguous.
    ordered = df.sort(ORDER_KEYS)

    # --- per-series sequence primitives (over GROUP_KEYS, never forward) ------
    dp = pl.col("p_event").diff().over(GROUP_KEYS)  # null on first-in-series
    dp_sign = dp.sign()  # +1/-1/0/null
    is_zero_tick = (dp == 0.0).fill_null(False)  # price unchanged vs prev
    is_price_change = (dp != 0.0).fill_null(False)  # strict change vs prev

    out = ordered.with_columns(
        # --- price-path -----------------------------------------------------
        # p_event already present; price_level is an explicit alias so the model
        # always sees the level (the gradient is price-dependent).
        price_level=pl.col("p_event"),
        dp_event=dp,
        roll_dp_3=dp.rolling_sum(window_size=3, min_samples=1).over(GROUP_KEYS),
        roll_dp_5=dp.rolling_sum(window_size=5, min_samples=1).over(GROUP_KEYS),
        roll_dp_10=dp.rolling_sum(window_size=10, min_samples=1).over(GROUP_KEYS),
        # --- size -----------------------------------------------------------
        log_usdc_amount=pl.col("usdc_amount").log1p(),
        roll_mean_size_5=pl.col("usdc_amount")
        .rolling_mean(window_size=5, min_samples=1)
        .over(GROUP_KEYS),
        roll_max_size_5=pl.col("usdc_amount")
        .rolling_max(window_size=5, min_samples=1)
        .over(GROUP_KEYS),
        # rank of the current size within the trailing window of 20 (incl.
        # current): 1.0 = largest seen in that window -> "unusually large".
        size_rank_20=pl.col("usdc_amount")
        .rolling_map(
            lambda s: (s <= s[-1]).sum() / s.len(),
            window_size=20,
            min_samples=1,
        )
        .over(GROUP_KEYS),
        # --- timing ---------------------------------------------------------
        dt_seconds=pl.col("block_timestamp").diff().over(GROUP_KEYS).cast(pl.Float64),
        # --- market context -------------------------------------------------
        neg_risk_flag=(pl.col("neg_risk") == "t"),
        trade_idx_in_series=pl.int_range(pl.len()).over(GROUP_KEYS),
        trades_so_far_in_series=(pl.int_range(pl.len()) + 1).over(GROUP_KEYS),
        # --- maker concentration (expanding, strictly-before) ---------------
        maker_cum_share=_maker_cum_share(),
    )

    # rolling mean inter-trade time depends on dt_seconds, so compute in a second
    # pass. Still strictly trailing (window of 5, current + 4 prior).
    out = out.with_columns(
        roll_mean_dt_5=pl.col("dt_seconds")
        .rolling_mean(window_size=5, min_samples=1)
        .over(GROUP_KEYS),
        maker_is_top=(pl.col("maker_cum_share") > cfg.maker_top_share_threshold),
    )

    # --- run structure: cumulative counts that reset on a state change -------
    # These need a running counter within each group; polars has no direct
    # "reset-on-change cumulative count", so we build it from a run-id (cum_sum
    # of the change indicator) and a cum_count within each run.
    out = _add_run_features(out, is_zero_tick, is_price_change, dp_sign)

    select_cols = GROUP_KEYS[:0] + ["condition_id", "asset_id", "seq"] + FEATURE_COLUMNS + [LABEL]
    # de-dup while preserving order (condition_id/asset_id appear in both lists)
    seen: set[str] = set()
    ordered_cols = [c for c in select_cols if not (c in seen or seen.add(c))]
    return out.select(ordered_cols)


def _add_run_features(
    out: pl.DataFrame,
    is_zero_tick: pl.Expr,
    is_price_change: pl.Expr,
    dp_sign: pl.Expr,
) -> pl.DataFrame:
    """Current-inclusive run-length features built without a Python loop.

    All three count CONSECUTIVE trades up to and including the current one and
    reset when the relevant state flips. They read the current trade's *price*
    (an observable) — never its direction.

      zero_tick_run             : consecutive same-price trades (Δp == 0),
                                  incl. current. First-in-series -> 0.
      signed_dp_run             : consecutive trades sharing the current Δp sign,
                                  incl. current. First-in-series / zero Δp -> 0.
      trades_since_price_change : trades since the last strict price change,
                                  incl. current. First-in-series -> 0.
    """
    # Materialize the boolean/sign expressions as columns so we can build the
    # run-id (cum_sum of "did the state just change") and count within each run.
    tmp = out.with_columns(
        _is_zero=is_zero_tick,
        _is_change=is_price_change,
        _sign=dp_sign.fill_null(0).cast(pl.Int8),
    )

    # A run breaks whenever the indicator differs from the PREVIOUS row in the
    # same series. The cum_sum of that break flag is a monotone run-id; the
    # position within (group, run-id) gives the consecutive length. Both the
    # shift and the cum_sum are .over(GROUP_KEYS) so a group never reads across
    # its boundary — strictly causal and per-series.
    def _run_id(state: pl.Expr) -> pl.Expr:
        broke = state != state.shift(1).over(GROUP_KEYS)
        return broke.cum_sum().over(GROUP_KEYS)

    zero_run_id = _run_id(pl.col("_is_zero"))
    sign_run_id = _run_id(pl.col("_sign"))
    change_run_id = pl.col("_is_change").cum_sum().over(GROUP_KEYS)

    tmp = tmp.with_columns(_zero_run_id=zero_run_id, _sign_run_id=sign_run_id)

    tmp = tmp.with_columns(
        # length of the current consecutive-equal block, then zero it out where
        # the block is not the "active" state (not a zero-tick / not a real run).
        _zero_len=(pl.int_range(pl.len()) + 1).over(["condition_id", "asset_id", "_zero_run_id"]),
        _sign_len=(pl.int_range(pl.len()) + 1).over(["condition_id", "asset_id", "_sign_run_id"]),
        # trades since the last strict price change, incl. current: position
        # within the block that starts at each price change.
        _since_change=(pl.int_range(pl.len())).over(["condition_id", "asset_id", change_run_id]),
    )

    tmp = tmp.with_columns(
        zero_tick_run=pl.when(pl.col("_is_zero"))
        .then(pl.col("_zero_len"))
        .otherwise(0)
        .cast(pl.Int64),
        # a "signed run" only exists where Δp has a nonzero sign; zero-tick and
        # first-in-series rows (sign 0) carry run length 0.
        signed_dp_run=pl.when(pl.col("_sign") != 0)
        .then(pl.col("_sign_len"))
        .otherwise(0)
        .cast(pl.Int64),
        trades_since_price_change=pl.col("_since_change").cast(pl.Int64),
    )

    return tmp.drop(
        "_is_zero",
        "_is_change",
        "_sign",
        "_zero_run_id",
        "_sign_run_id",
        "_zero_len",
        "_sign_len",
        "_since_change",
    )
