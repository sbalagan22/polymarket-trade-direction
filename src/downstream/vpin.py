"""VPIN (Volume-Synchronized Probability of Informed Trading) per market, under a
given trade-direction source (Phase 4).

Construction (Easley, López de Prado & O'Hara), stated for reproducibility:
  * Work WITHIN each market (condition_id), trades in the locked tape order.
  * Equal-VOLUME buckets: walk the trade tape accumulating ``usdc_amount`` until a
    bucket reaches ``cfg.vpin_bucket_usdc`` notional, then start a new bucket. A
    trade is NOT split across buckets (a trade lands wholly in the bucket it
    completes); this keeps direction attribution per trade intact. The final
    partial bucket of a market is DROPPED (it has not reached full volume), so
    every retained bucket has comparable volume.
  * Per bucket: signed buy/sell volume from the DIRECTION SOURCE — buy volume is
    ``usdc_amount`` where D=+1, sell volume where D=-1 — then the bucket order
    imbalance OI = |buy_vol - sell_vol| / total_vol  in [0, 1].
  * VPIN for the market = mean of OI over the last ``cfg.vpin_n_buckets`` buckets
    (a rolling window); we report ONE VPIN per market = the mean OI over all of
    its buckets once it has at least ``cfg.vpin_n_buckets`` buckets, else null
    (too few buckets to form the window). This single per-market VPIN is what the
    recovery evaluation aggregates — market-level, never bucket-level IID.

The direction source enters ONLY through the sign of D; the bucketing (which
depends only on ``usdc_amount``, identical across sources) is shared, so two
sources differ purely in their buy/sell attribution — exactly the comparison we
want. Ground-truth D gives the target VPIN; classified sources are scored against
it in ``evaluate_downstream``.
"""

from __future__ import annotations

import polars as pl

from src.config import Config

_KEY = ["condition_id", "asset_id", "seq"]


def _assign_buckets(df: pl.DataFrame, bucket_usdc: float) -> pl.DataFrame:
    """Assign each trade an equal-volume bucket index WITHIN its market.

    Bucket id = floor(cumulative usdc BEFORE this trade / bucket_usdc), computed
    per (condition_id, asset_id) in tape order. Using the pre-trade cumulative
    volume means a trade joins the bucket it helps fill; a bucket closes once the
    running total crosses the next multiple of bucket_usdc.
    """
    grp = ["condition_id", "asset_id"]
    # cumulative volume STRICTLY BEFORE each trade, per asset-leg series: cum_sum
    # then shift(1) within the group so the first trade of a series sees 0 (not the
    # prior series' total). Both ops are .over(grp) so no series reads across legs.
    cum_before = pl.col("usdc_amount").cum_sum().over(grp).shift(1).over(grp).fill_null(0.0)
    return df.sort(["condition_id", "asset_id", "block_timestamp", "seq"]).with_columns(
        _bucket=(cum_before / bucket_usdc).floor().cast(pl.Int64)
    )


def bucket_imbalances(
    df: pl.DataFrame, direction_col: str, cfg: Config | None = None
) -> pl.DataFrame:
    """Per-bucket order imbalance for one direction source.

    Returns one row per (condition_id, asset_id, _bucket) with columns
    ``[condition_id, asset_id, _bucket, total_vol, oi]`` where
    ``oi = |buy_vol - sell_vol| / total_vol``. ``direction_col`` holds D in
    {+1,-1}. Partial final buckets are kept here and trimmed in ``vpin_per_market``
    (a bucket is "full" only if its trades crossed a bucket boundary).
    """
    cfg = cfg or Config()
    bucketed = _assign_buckets(df, cfg.vpin_bucket_usdc)
    signed = bucketed.with_columns(
        _buy=pl.when(pl.col(direction_col) == 1).then(pl.col("usdc_amount")).otherwise(0.0),
        _sell=pl.when(pl.col(direction_col) == -1).then(pl.col("usdc_amount")).otherwise(0.0),
    )
    per_bucket = signed.group_by(["condition_id", "asset_id", "_bucket"]).agg(
        buy_vol=pl.col("_buy").sum(),
        sell_vol=pl.col("_sell").sum(),
        total_vol=pl.col("usdc_amount").sum(),
    )
    return per_bucket.with_columns(
        oi=(pl.col("buy_vol") - pl.col("sell_vol")).abs() / pl.col("total_vol")
    ).sort(["condition_id", "asset_id", "_bucket"])


def vpin_per_market(
    df: pl.DataFrame, direction_col: str, cfg: Config | None = None
) -> pl.DataFrame:
    """One VPIN value per market (condition_id) for the given direction source.

    VPIN = mean bucket order-imbalance over the market's full-volume buckets,
    requiring at least ``cfg.vpin_n_buckets`` buckets (else the market is dropped:
    too short to form the rolling window). The last bucket of each
    (condition_id, asset_id) series is dropped as a partial bucket.

    Returns ``[condition_id, vpin]`` (one row per market). A market may span
    multiple asset legs; buckets are formed per leg and pooled at the
    condition_id level for the final mean.
    """
    cfg = cfg or Config()
    per_bucket = bucket_imbalances(df, direction_col, cfg)

    # Drop the final (partial) bucket of each asset-leg series.
    max_bucket = per_bucket.group_by(["condition_id", "asset_id"]).agg(
        _max_bucket=pl.col("_bucket").max()
    )
    full = per_bucket.join(max_bucket, on=["condition_id", "asset_id"]).filter(
        pl.col("_bucket") < pl.col("_max_bucket")
    )

    return (
        full.group_by("condition_id")
        .agg(vpin=pl.col("oi").mean(), n_buckets=pl.len())
        .filter(pl.col("n_buckets") >= cfg.vpin_n_buckets)
        .select(["condition_id", "vpin"])
        .sort("condition_id")
    )


def vpin_all_sources(
    df: pl.DataFrame, direction_cols: dict[str, str], cfg: Config | None = None
) -> pl.DataFrame:
    """VPIN per market for every direction source, joined into one wide frame.

    ``direction_cols`` maps source name -> the D column in ``df`` (e.g.
    ``{"ground_truth": "D_true", "gbt": "D_gbt", ...}``). Returns one row per
    market with a ``vpin_<source>`` column for each source, INNER-joined so every
    retained market has a VPIN under all sources (identical bucketing => identical
    market set, but the inner join makes that explicit).
    """
    cfg = cfg or Config()
    out: pl.DataFrame | None = None
    for source, col in direction_cols.items():
        per_market = vpin_per_market(df, col, cfg).rename({"vpin": f"vpin_{source}"})
        out = per_market if out is None else out.join(per_market, on="condition_id", how="inner")
    assert out is not None
    return out.sort("condition_id")
