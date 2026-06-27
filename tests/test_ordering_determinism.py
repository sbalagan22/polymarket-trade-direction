"""Determinism check for within-market trade ordering.

Phase 2 sequence features (run length, zero-tick run length, Δp) depend on a
stable, reproducible ordering of trades within each (condition_id, asset_id)
series. The ordering is established in load.py: trades are sorted by
block_timestamp, then by a PRICE-AXIS-FREE, data-derived tiebreaker — stable
seeded hashes of taker, maker, usdc_amount, then a hash of the full label-free
row content — and 'seq' is the row index over that order. The downstream sort
key is (condition_id, asset_id, block_timestamp, seq).

`seq` is NOT a stored column. Because the tiebreaker is fully data-derived, the
ordering must be reproducible from the data ALONE — independent of polars'
multithreaded scan/sort emission order. Two checks here:

  1. Two independent fresh reads produce identical within-market sequences.
  2. Re-deriving the order from a deliberately SHUFFLED input reproduces the
     same label-free ordering. This is the strong contract check: it fails if
     any feature-relevant row position depends on scan order rather than data.

Run on a deterministic subset of markets (smallest condition_ids) so it is fast
but still exercises tie-heavy series (~53% of rows tie on token+second).
"""

from __future__ import annotations

import polars as pl
import pytest

from src.config import Config
from src.data.filters import apply_filters
from src.data.load import _COLUMNS, _daily_glob, load_month
from src.data.normalize import add_normalized

# How many markets to fingerprint. Deterministic selection (sorted condition_id).
_N_MARKETS = 50
_ORDER_KEYS = ["condition_id", "asset_id", "block_timestamp", "seq"]
# Content signature of a trade — what its position in the sequence must pin down.
_SIG = ["block_timestamp", "price", "usdc_amount", "taker", "taker_direction", "D"]
# Label-FREE signature: exactly what Phase-2 sequence features may read. The
# ordering of these fields must be reproducible from data alone (no label).
_SIG_LABEL_FREE = ["block_timestamp", "price", "usdc_amount", "taker", "maker"]


def _pipeline(cfg: Config) -> pl.DataFrame:
    """One independent, fresh load -> filter -> normalize."""
    return add_normalized(apply_filters(load_month(cfg), cfg)[0])


def _ordered_subset(df: pl.DataFrame, markets: list[str]) -> pl.DataFrame:
    """Within-market ordered sequences for a fixed market subset."""
    return (
        df.filter(pl.col("condition_id").is_in(markets))
        .sort(_ORDER_KEYS)
        .select(["condition_id", "asset_id", *_SIG])
    )


def _assign_seq_from_shuffled() -> pl.DataFrame:
    """Re-derive load_month's deterministic ordering from a SHUFFLED scan.

    Mirrors load_month's tiebreaker exactly but feeds it rows in randomized
    order; if the key is truly data-derived, 'seq' lands identically anyway.
    """
    cfg = Config()
    raw = pl.scan_parquet(_daily_glob(cfg)).select(_COLUMNS).collect()
    shuffled = raw.sample(fraction=1.0, shuffle=True, seed=20240623)
    content_hash = pl.struct(
        "block_timestamp", "price", "usdc_amount", "taker", "maker"
    ).hash(seed=0)
    return (
        shuffled.with_columns(
            _taker_hash=pl.col("taker").hash(seed=0),
            _maker_hash=pl.col("maker").hash(seed=0),
            _usdc_hash=pl.col("usdc_amount").hash(seed=0),
            _content_hash=content_hash,
        )
        .sort(
            ["block_timestamp", "_taker_hash", "_maker_hash", "_usdc_hash", "_content_hash"],
            maintain_order=True,
        )
        .drop("_taker_hash", "_maker_hash", "_usdc_hash", "_content_hash")
        .with_row_index("seq")
    )


def _data_available() -> bool:
    cfg = Config()
    return any((cfg.data_dir / "daily_aligned").glob(f"{cfg.month}-*.parquet"))


@pytest.mark.skipif(not _data_available(), reason="daily_aligned month not downloaded")
def test_within_market_ordering_is_identical_across_fresh_reads():
    cfg = Config()

    # First independent pipeline run.
    a = _pipeline(cfg)
    # Deterministic market subset: smallest condition_ids lexicographically.
    markets = sorted(a["condition_id"].unique().to_list())[:_N_MARKETS]
    a_seq = _ordered_subset(a, markets)

    # Second fully independent pipeline run (fresh parquet read).
    b = _pipeline(cfg)
    b_seq = _ordered_subset(b, markets)

    assert a_seq.height == b_seq.height, "subset row counts differ across reads"
    # Same trades in the same positions: frames must be row-for-row identical.
    assert a_seq.equals(b_seq), (
        "Within-market ordering changed across two fresh reads: a trade's "
        "position in a (condition_id, asset_id) sequence is not reproducible."
    )


@pytest.mark.skipif(not _data_available(), reason="daily_aligned month not downloaded")
def test_label_free_ordering_is_invariant_to_input_scan_order():
    """Strong contract check: the feature-relevant ordering must be a function of
    the data, not of polars' scan/thread emission order. Re-deriving 'seq' from
    a shuffled input must yield the identical label-free within-market order."""
    cfg = Config()

    canonical = load_month(cfg).sort(_ORDER_KEYS).select(["asset_id", *_SIG_LABEL_FREE])
    from_shuffled = (
        _assign_seq_from_shuffled().sort(_ORDER_KEYS).select(["asset_id", *_SIG_LABEL_FREE])
    )

    assert canonical.equals(from_shuffled), (
        "Label-free within-market ordering changed when the input scan order was "
        "shuffled: at least one feature-relevant row position depends on scan "
        "order, not on the data. The content-hash tiebreaker should make this "
        "fully deterministic by contract."
    )
