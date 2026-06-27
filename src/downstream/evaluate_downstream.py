"""Phase 4 recovery evaluation: do ML-predicted directions reconstruct the
ground-truth VPIN / OFI better than the corrected tick rule?

For VPIN and for OFI separately, each market contributes ONE metric value under
each direction source (ground_truth, corrected_tr, gbt, cnn). We compare each
classified source's per-market vector against the ground-truth per-market vector
ACROSS markets:

  * Pearson correlation   — linear agreement with the ground-truth metric.
  * Spearman correlation  — rank agreement (robust to the metric's scale/outliers).
  * MAE = mean |classified - ground_truth|  over markets.
  * bias = mean (classified - ground_truth) over markets (signed).

The unit of analysis is the MARKET — we never treat VPIN buckets or individual
trades as independent observations. Correlations and errors are computed over the
vector of per-market values. Ground truth is the target only; it is never an input
to a classified-source metric.

Outputs (every number traces here):
  outputs/phase4/vpin_recovery.json
  outputs/phase4/ofi_recovery.json
Each holds, per classified source, {pearson, spearman, mae, bias, n_markets} plus
the construction parameters. The runner prints the source x metric summary tables.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    # rank-transform then Pearson on ranks (no scipy dependency).
    rx = pl.Series(x).rank(method="average").to_numpy()
    ry = pl.Series(y).rank(method="average").to_numpy()
    return _pearson(rx, ry)


def recovery_metrics(
    per_market: pl.DataFrame,
    truth_col: str,
    source_cols: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Recovery stats for each classified source vs the ground-truth column.

    Parameters
    ----------
    per_market : one row per market, with ``truth_col`` and each source column.
    truth_col  : the ground-truth metric column name.
    source_cols: {source name -> metric column} for the classified sources
                 (corrected_tr, gbt, cnn). Ground truth is excluded here.

    Returns ``{source: {pearson, spearman, mae, bias, n_markets}}``.
    """
    truth = per_market[truth_col].to_numpy().astype(np.float64)
    out: dict[str, dict[str, float]] = {}
    for source, col in source_cols.items():
        vals = per_market[col].to_numpy().astype(np.float64)
        diff = vals - truth
        out[source] = {
            "pearson": _pearson(vals, truth),
            "spearman": _spearman(vals, truth),
            "mae": float(np.abs(diff).mean()),
            "bias": float(diff.mean()),
            "n_markets": int(len(truth)),
        }
    return out


def _verdict(stats: dict[str, dict[str, float]], key: str = "pearson") -> str:
    """Plain statement of whether ML beats corrected-TR on the chosen stat."""
    base = stats.get("corrected_tr", {}).get(key, float("nan"))
    parts = []
    for ml in ("gbt", "cnn"):
        if ml in stats:
            delta = stats[ml][key] - base
            verb = "better than" if delta > 0 else "worse than"
            parts.append(f"{ml} {verb} corrected_tr ({stats[ml][key]:.4f} vs {base:.4f})")
    return "; ".join(parts)


def summarize(stats: dict[str, dict[str, float]], metric_name: str) -> pl.DataFrame:
    """source x (pearson, spearman, mae, bias) table for printing."""
    rows = []
    for source, s in stats.items():
        rows.append(
            {
                "metric": metric_name,
                "source": source,
                "pearson": round(s["pearson"], 4),
                "spearman": round(s["spearman"], 4),
                "mae": s["mae"],
                "bias": s["bias"],
            }
        )
    return pl.DataFrame(rows)
