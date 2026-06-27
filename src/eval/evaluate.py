"""Phase-3 evaluation harness: every direction source vs. ground truth, on the
held-out TEST period only.

Direction sources compared (all scored against the true label D on the SAME test
set, for comparability):
  * corrected-TR  — the price-bin-corrected tick rule (flip map refit on train,
                    applied on test); the real baseline to beat.
  * gbt           — LightGBM classifier.
  * sequence      — GRU sequence model.
Ground truth D is also reported as a trivial "source" (accuracy 1.0) only as a
sanity anchor in the printed table; it is not written as a comparison row.

Metrics per source:
  * overall accuracy on test;
  * accuracy by p_event DECILE (the headline: classical rules carry a price
    gradient; we show whether the ML models are flatter) -> table decile -> acc;
  * accuracy by category;
  * MARKET-CLUSTERED standard error: trades within a condition_id are not
    independent, so we do NOT report naive per-trade IID CIs. We use a block
    (cluster) bootstrap over markets: resample condition_ids with replacement,
    recompute the trade-weighted accuracy each replicate, and take the SD of the
    replicate accuracies as the clustered SE. Method is stated in metrics.json.

Outputs (every paper number traces here):
  outputs/phase3/metrics.json            overall + clustered SE per source, split
  outputs/phase3/accuracy_by_decile.csv  decile x source accuracy
  outputs/phase3/accuracy_by_category.csv category x source accuracy
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.config import Config

LABEL = "D"


# --- core metrics ----------------------------------------------------------


def accuracy(true_d: pl.Series, pred_d: pl.Series) -> float:
    return float((true_d.to_numpy() == pred_d.to_numpy()).mean())


def _correct_array(true_d: pl.Series, pred_d: pl.Series) -> np.ndarray:
    return (true_d.to_numpy() == pred_d.to_numpy()).astype(np.float64)


def clustered_se(
    correct: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> float:
    """Market-clustered SE of overall accuracy via block (cluster) bootstrap.

    Resample whole clusters (condition_ids) WITH REPLACEMENT n_boot times; each
    replicate's statistic is the trade-weighted accuracy over the resampled
    clusters (so a market contributes all its trades together). The SE is the
    standard deviation of the replicate accuracies. This accounts for
    within-market correlation that a per-trade IID SE would understate.
    """
    rng = np.random.default_rng(seed)
    # group correctness by cluster -> (sum_correct, n_trades) per cluster.
    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(uniq)
    sum_correct = np.zeros(n_clusters)
    n_trades = np.zeros(n_clusters)
    np.add.at(sum_correct, inv, correct)
    np.add.at(n_trades, inv, 1.0)

    accs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        accs[b] = sum_correct[pick].sum() / n_trades[pick].sum()
    return float(accs.std(ddof=1))


def _accuracy_by_group(
    df: pl.DataFrame, source_preds: dict[str, pl.Series], group_col: str
) -> pl.DataFrame:
    """Long->wide table of accuracy per group value per source."""
    base = df.select([group_col, LABEL])
    frames = []
    for name, pred in source_preds.items():
        scored = base.with_columns(_correct=(pl.col(LABEL) == pred).cast(pl.Float64))
        agg = scored.group_by(group_col).agg(
            pl.col("_correct").mean().alias(name),
            pl.len().alias(f"n_{name}"),
        )
        frames.append(agg)
    out = frames[0]
    for fr in frames[1:]:
        out = out.join(fr, on=group_col, how="full", coalesce=True)
    # keep one n column (trade counts are identical across sources on same rows)
    n_cols = [c for c in out.columns if c.startswith("n_")]
    out = out.rename({n_cols[0]: "n_trades"}).drop(n_cols[1:])
    return out.sort(group_col)


def _decile_expr(n_deciles: int) -> pl.Expr:
    """p_event in [0,1] -> decile index 0..n-1 (clipped)."""
    return (pl.col("p_event") * n_deciles).floor().clip(0, n_deciles - 1).cast(pl.Int64)


# --- top-level harness -----------------------------------------------------


def evaluate_sources(
    test_df: pl.DataFrame,
    source_preds: dict[str, pl.Series],
    cfg: Config | None = None,
) -> dict:
    """Compute all Phase-3 metrics for the given direction sources on test_df.

    Parameters
    ----------
    test_df : the TEST feature frame. Must carry ``p_event``, ``category``,
        ``condition_id`` and the label ``D``. Each source's prediction Series
        must be row-aligned to test_df (same order, same length).
    source_preds : {source_name -> predicted D Series in {+1,-1}}.
    cfg : Config (deciles, bootstrap count, seed).

    Returns
    -------
    A dict with overall accuracy + clustered SE per source, the decile and
    category tables (as polars frames), and the bootstrap method string.
    """
    cfg = cfg or Config()
    true_d = test_df[LABEL]
    cluster_ids = test_df["condition_id"].to_numpy()

    overall = {}
    for name, pred in source_preds.items():
        if len(pred) != test_df.height:
            raise ValueError(f"source {name!r} pred length {len(pred)} != test {test_df.height}")
        corr = _correct_array(true_d, pred)
        overall[name] = {
            "accuracy": accuracy(true_d, pred),
            "clustered_se": clustered_se(corr, cluster_ids, cfg.n_bootstrap, cfg.seed),
            "n_test": test_df.height,
        }

    with_decile = test_df.with_columns(decile=_decile_expr(cfg.n_price_deciles))
    by_decile = _accuracy_by_group(with_decile, source_preds, "decile")
    by_category = _accuracy_by_group(test_df, source_preds, "category")

    return {
        "overall": overall,
        "by_decile": by_decile,
        "by_category": by_category,
        "clustered_se_method": (
            f"block (cluster) bootstrap over condition_id, "
            f"{cfg.n_bootstrap} resamples, trade-weighted accuracy, seed={cfg.seed}"
        ),
        "n_test_markets": int(test_df["condition_id"].n_unique()),
    }
