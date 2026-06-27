"""Order Flow Imbalance (OFI) per market, under a given trade-direction source
(Phase 4).

OFI = signed dollar order flow = sum over the window of ``D * usdc_amount``, where
D in {+1,-1} is the (source) taker direction on the event axis. A positive OFI
means net buy-side (event-probability-increasing) dollar pressure.

Window (stated for reproducibility): the WHOLE test period per market. We compute
ONE OFI per ``condition_id`` over all of that market's test trades — i.e.
``cfg.ofi_window`` is the full per-market test window, not a rolling sub-window.
This matches the recovery evaluation's market-level aggregation: each market
contributes a single OFI value under each source, scored against the ground-truth
OFI for the same market. (A rolling intra-market window would produce many
correlated per-bucket values that we must not treat as IID; collapsing to one
value per market avoids that and keeps the unit of analysis the market.)

We also report a SCALE-FREE variant, ``ofi_norm`` = OFI / total_dollar_volume in
[-1, 1], so the cross-market correlation is not dominated by a few huge markets;
both raw and normalized OFI are evaluated downstream.

The direction source enters only through the sign of D; ``usdc_amount`` is shared
across sources, so sources differ purely in buy/sell attribution. Ground-truth D
gives the target OFI.
"""

from __future__ import annotations

import polars as pl

from src.config import Config


def ofi_per_market(df: pl.DataFrame, direction_col: str) -> pl.DataFrame:
    """One OFI value per market (condition_id) for the given direction source.

    Returns ``[condition_id, ofi, ofi_norm]`` where ``ofi = sum(D * usdc_amount)``
    over the market's test trades and ``ofi_norm = ofi / sum(usdc_amount)`` in
    [-1, 1]. ``direction_col`` holds D in {+1,-1}.
    """
    signed = df.with_columns(_signed=pl.col(direction_col).cast(pl.Float64) * pl.col("usdc_amount"))
    return (
        signed.group_by("condition_id")
        .agg(
            ofi=pl.col("_signed").sum(),
            _total=pl.col("usdc_amount").sum(),
        )
        .with_columns(ofi_norm=pl.col("ofi") / pl.col("_total"))
        .select(["condition_id", "ofi", "ofi_norm"])
        .sort("condition_id")
    )


def ofi_all_sources(
    df: pl.DataFrame, direction_cols: dict[str, str], cfg: Config | None = None
) -> pl.DataFrame:
    """OFI per market for every direction source, joined into one wide frame.

    ``direction_cols`` maps source name -> the D column in ``df``. Returns one row
    per market with ``ofi_<source>`` and ``ofi_norm_<source>`` columns, inner-
    joined across sources (the market set is identical across sources, since OFI
    is defined for every market with >=1 trade).
    """
    cfg = cfg or Config()  # kept for signature symmetry with vpin_all_sources
    _ = cfg
    out: pl.DataFrame | None = None
    for source, col in direction_cols.items():
        per_market = ofi_per_market(df, col).rename(
            {"ofi": f"ofi_{source}", "ofi_norm": f"ofi_norm_{source}"}
        )
        out = per_market if out is None else out.join(per_market, on="condition_id", how="inner")
    assert out is not None
    return out.sort("condition_id")
