"""Within-month temporal split for the Phase-3 classifiers (leakage-safe).

The classifier is trained on the EARLIEST ``cfg.train_frac`` of the development
month (by wall-clock ``block_timestamp``) and tested on the remainder. The split
is on a single GLOBAL timestamp cutoff, NOT per-market: every trade with
``block_timestamp <= cutoff`` is train, everything after is test. A per-market
split would let a market's late trades land in train while its early trades land
in test (or vice-versa); a global cutoff guarantees the test period is strictly
later in time than the train period for the panel as a whole, which is the
temporal-generalization claim the paper makes ("train on earlier, test on later").

Why a global cutoff is the leakage-safe choice here
---------------------------------------------------
Phase-2 features are already computed causally PER (condition_id, asset_id) series
in ``src/features/build.py`` — every feature at trade t reads only trades <= t in
that market. So a feature row is valid on its own regardless of where the cutoff
falls; we do NOT recompute features across the boundary. The only remaining
leakage risk is the LABEL/training signal: a model must never be fit on a trade
that is contemporaneous-or-later than a test trade. The global timestamp cutoff
enforces exactly that — all training trades precede all test trades in time.

Boundary tie handling
---------------------
Trades sharing the cutoff second go to TRAIN (``<= cutoff``), so no test trade is
simultaneous with a train trade; the test set is strictly ``> cutoff``. The cutoff
is the ``block_timestamp`` at the ``train_frac`` row-quantile of the
time-and-seq-ordered panel, matching ``baselines.reproduce.temporal_split``'s
row-fraction convention so the corrected-TR baseline and the ML models are
evaluated on the *same* test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from src.config import Config

# Ordering used to locate the cutoff row. Identical to the baseline split so all
# direction sources share one test period. block_timestamp is the time axis; seq
# is the deterministic within-second tiebreaker from load.py (never price/label).
_SPLIT_ORDER = ["block_timestamp", "seq"]


@dataclass(frozen=True)
class SplitInfo:
    """Reportable facts about the temporal split (no data, just the boundary)."""

    cutoff_timestamp: int
    train_frac: float
    train_rows: int
    test_rows: int
    train_n_markets: int
    test_n_markets: int

    def as_dict(self) -> dict:
        return {
            "cutoff_timestamp": self.cutoff_timestamp,
            "train_frac": self.train_frac,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "train_n_markets": self.train_n_markets,
            "test_n_markets": self.test_n_markets,
        }


def make_split(
    features_df: pl.DataFrame, cfg: Config | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, SplitInfo]:
    """Split a feature frame into (train, test, info) on a global time cutoff.

    Parameters
    ----------
    features_df : output of ``build_features`` for one month. Must carry
        ``block_timestamp``, ``seq``, and ``condition_id`` in addition to the
        feature columns and label. (``build_features`` keeps the key but drops
        block_timestamp; callers join it back — see ``eval.evaluate`` — so this
        function requires it to be present.)
    cfg : Config; uses ``cfg.train_frac``. Defaults to ``Config()``.

    Returns
    -------
    (train_df, test_df, info)
        train_df : rows with block_timestamp <= cutoff (earliest train_frac).
        test_df  : rows with block_timestamp >  cutoff (the held-out remainder).
        info     : SplitInfo with the cutoff and train/test row + market counts.

    The two frames are disjoint, cover the whole input, and are returned in the
    locked time order. Features are NOT recomputed — each row keeps the causal
    feature values it already had.
    """
    cfg = cfg or Config()
    required = {"block_timestamp", "seq", "condition_id"}
    missing = required - set(features_df.columns)
    if missing:
        raise ValueError(
            f"make_split needs {sorted(required)} on the feature frame; missing {sorted(missing)}"
        )

    ordered = features_df.sort(_SPLIT_ORDER)
    n = ordered.height
    if n == 0:
        raise ValueError("make_split received an empty feature frame")

    # Cutoff = block_timestamp at the train_frac row-quantile. Using the row at
    # that index (not a raw timestamp quantile) keeps the train fraction aligned
    # with the baseline's row-count split. Trades at the cutoff second join train.
    cut_idx = int(round(n * cfg.train_frac))
    cut_idx = min(max(cut_idx, 1), n - 1)  # guarantee both sides non-empty
    cutoff_ts = int(ordered["block_timestamp"][cut_idx - 1])

    train_df = ordered.filter(pl.col("block_timestamp") <= cutoff_ts)
    test_df = ordered.filter(pl.col("block_timestamp") > cutoff_ts)

    info = SplitInfo(
        cutoff_timestamp=cutoff_ts,
        train_frac=cfg.train_frac,
        train_rows=train_df.height,
        test_rows=test_df.height,
        train_n_markets=train_df["condition_id"].n_unique(),
        test_n_markets=test_df["condition_id"].n_unique(),
    )
    return train_df, test_df, info
