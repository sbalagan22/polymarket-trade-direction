"""Bulk Volume Classification (Easley, Lopez de Prado, O'Hara).

Standard BVC: within each (condition_id, asset_id) token series ordered by
(block_timestamp, seq), accumulate trades into equal-volume buckets. For each
bucket, the estimated buy fraction is

    f_buy = Phi( dP / sigma )

where dP is the bucket's net price change (last p_event in the bucket minus the
last p_event of the previous bucket), sigma is the std-dev of bucket price
changes within the series, and Phi is the standard-normal CDF. A bucket is
classified BUY (+1) if f_buy > 0.5, else SELL (-1); that direction is assigned
to every trade in the bucket.

Returns D_hat (Int8, {+1,-1}) aligned to df row order. Reads ONLY p_event,
usdc_amount, and ordering keys — never taker_direction or D.

Note: f_buy > 0.5  <=>  dP > 0 (Phi is monotone increasing, Phi(0)=0.5), so the
>0.5 threshold is exactly sign(dP); sigma only scales the (threshold-irrelevant)
magnitude. We therefore classify by sign(dP), which is identical to the f_buy
test but sigma-free and numerically robust. A later phase that needs the
continuous buy-fraction can add Phi(dP/sigma) back.

Fully vectorized in polars (no per-group Python): assign each trade a bucket id
from cumulative volume, take each bucket's terminal p_event, diff across buckets
within the series, classify, and broadcast back to trades.
"""

from __future__ import annotations

import polars as pl

ORDER_KEYS = ["condition_id", "asset_id", "block_timestamp", "seq"]
GROUP_KEYS = ["condition_id", "asset_id"]

# Equal-volume bucket size in USDC.e notional.
DEFAULT_BUCKET_USDC = 1000.0


def bvc(df: pl.DataFrame, bucket_usdc: float = DEFAULT_BUCKET_USDC) -> pl.Series:
    """Standard BVC. Returns D_hat (Int8, {+1,-1}) in df row order."""
    ordered = df.with_row_index("_orig").sort(ORDER_KEYS)

    # Bucket id within each token series from cumulative notional volume.
    with_bucket = ordered.with_columns(
        _bucket=(pl.col("usdc_amount").cum_sum().over(GROUP_KEYS) / bucket_usdc)
        .floor()
        .cast(pl.Int64)
    )

    # Terminal p_event per (group, bucket) = last trade's p_event in that bucket
    # (rows are already in order). One row per bucket.
    bucket_terminal = (
        with_bucket.group_by(GROUP_KEYS + ["_bucket"], maintain_order=True)
        .agg(_last_p=pl.col("p_event").last())
        .sort(GROUP_KEYS + ["_bucket"])
    )

    # dP across consecutive buckets within a series (first bucket -> 0), then the
    # bucket buy-direction by the sign of dP (== f_buy > 0.5).
    bucket_dir = bucket_terminal.with_columns(
        _dP=pl.col("_last_p").diff().over(GROUP_KEYS).fill_null(0.0)
    ).with_columns(_bdir=pl.when(pl.col("_dP") > 0).then(1).otherwise(-1).cast(pl.Int8))

    # Broadcast bucket direction back to trades and restore original order.
    out = with_bucket.join(
        bucket_dir.select(GROUP_KEYS + ["_bucket", "_bdir"]),
        on=GROUP_KEYS + ["_bucket"],
        how="left",
    ).sort("_orig")
    return out["_bdir"].rename("D_hat").cast(pl.Int8)
