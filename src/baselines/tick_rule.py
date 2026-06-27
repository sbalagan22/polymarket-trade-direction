"""Classic tick rule on the normalized event-probability series.

Within each (condition_id, asset_id) token series, ordered by
(block_timestamp, seq):
    uptick   (p_event increases vs. previous trade) -> +1
    downtick (p_event decreases)                    -> -1
    zero-tick (no change)                           -> repeat the last NON-ZERO
                                                       inference in the series
    first trade in the series                       -> +1 (default)

Returns an Int8 Series D_hat in {+1,-1} aligned to the input row order. Reads
ONLY p_event and the ordering keys — never taker_direction or D.

Fully vectorized in polars: sign-of-diff per group, then forward-fill the last
non-zero sign across zero-ticks, then fill the leading null (first trade) with
+1. This is exactly the loop in the docstring, expressed without Python.
"""

from __future__ import annotations

import polars as pl

ORDER_KEYS = ["condition_id", "asset_id", "block_timestamp", "seq"]
GROUP_KEYS = ["condition_id", "asset_id"]


def tick_rule(df: pl.DataFrame) -> pl.Series:
    """Vectorized tick rule. Returns D_hat (Int8, {+1,-1}) in df row order."""
    ordered = df.with_row_index("_orig").sort(ORDER_KEYS)

    # Raw tick sign per trade vs. the previous trade in its token series.
    #   diff > 0 -> +1, diff < 0 -> -1, diff == 0 -> null (zero-tick),
    #   first trade -> null (no previous).
    raw_sign = pl.col("p_event").diff().over(GROUP_KEYS).sign().cast(pl.Int8).replace({0: None})

    out = (
        ordered.with_columns(_sign=raw_sign)
        # zero-ticks carry the last non-zero inference forward within the group
        .with_columns(_filled=pl.col("_sign").forward_fill().over(GROUP_KEYS))
        # leading trades with no prior non-zero sign default to +1
        .with_columns(_dhat=pl.col("_filled").fill_null(1).cast(pl.Int8))
        .sort("_orig")
    )
    return out["_dhat"].rename("D_hat")
