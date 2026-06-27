"""Price-bin-corrected tick rule — the real baseline to beat.

The raw tick rule is near-random in aggregate but has a strong, systematic
price-level bias (the paper's Table 11 gradient: accuracy > 0.5 at low prices,
< 0.5 at high prices). A reviewer who saw Table 11 would build the trivial
correction: in price bins where the tick rule is worse than a coin flip, flip
its prediction. This module implements that, fit leakage-safe.

Procedure:
  1. On the FIT slice only: bin trades by cfg.bin_width on p_event, compute the
     raw tick-rule accuracy per bin (this is the only place the label is read —
     for FITTING the correction, exactly as the paper's Table 11 is computed).
  2. Build a flip map: bins with fit accuracy < 0.5 get flipped at eval time.
  3. On the EVAL slice: run the raw tick rule, then flip predictions whose
     p_event falls in a flagged bin. Bins unseen in fit are not flipped.

The flip map is FIT on the train slice and APPLIED to the eval slice; no eval
label touches the map. Returns eval-slice D_hat aligned to the eval frame's row
order.
"""

from __future__ import annotations

import polars as pl

from src.baselines.tick_rule import tick_rule
from src.config import Config


def _bin_expr(bin_width: float) -> pl.Expr:
    """Left edge of the price bin containing p_event, e.g. 0.01-wide bins."""
    return (pl.col("p_event") / bin_width).floor().cast(pl.Int64)


def fit_flip_map(fit_df: pl.DataFrame, cfg: Config) -> set[int]:
    """Bins (by integer index) where raw tick-rule accuracy < 0.5 on fit slice.

    Reads the ground-truth D — but ONLY on the fit slice, ONLY to fit the
    correction (mirroring how the paper computes Table 11). This is the one
    sanctioned label use; eval never feeds the map.
    """
    scored = fit_df.with_columns(
        _dhat=tick_rule(fit_df),
        _bin=_bin_expr(cfg.bin_width),
    )
    per_bin = scored.group_by("_bin").agg(
        acc=(pl.col("_dhat") == pl.col("D")).mean(),
    )
    flip_bins = per_bin.filter(pl.col("acc") < 0.5)["_bin"].to_list()
    return set(flip_bins)


def corrected_tick_rule(eval_df: pl.DataFrame, flip_map: set[int], cfg: Config) -> pl.Series:
    """Apply the fitted flip map to the eval slice. Returns D_hat in row order."""
    scored = eval_df.with_columns(
        _dhat=tick_rule(eval_df),
        _bin=_bin_expr(cfg.bin_width),
    )
    corrected = scored.with_columns(
        _corr=pl.when(pl.col("_bin").is_in(list(flip_map)))
        .then(-pl.col("_dhat"))
        .otherwise(pl.col("_dhat"))
        .cast(pl.Int8)
    )
    return corrected["_corr"].rename("D_hat")
