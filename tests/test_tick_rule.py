"""Synthetic-data tests for the tick rule: uptick / downtick / zero-tick logic."""

from __future__ import annotations

import polars as pl

from src.baselines.tick_rule import tick_rule


def _series(p_events: list[float], group: str = "m") -> pl.DataFrame:
    """One market-token series with explicit ascending order keys."""
    n = len(p_events)
    return pl.DataFrame(
        {
            "condition_id": [group] * n,
            "asset_id": [group] * n,
            "block_timestamp": list(range(n)),
            "seq": list(range(n)),
            "p_event": p_events,
        }
    )


def test_first_trade_defaults_to_plus_one():
    out = tick_rule(_series([0.5]))
    assert out.to_list() == [1]


def test_uptick_is_buy_downtick_is_sell():
    # 0.50 -> 0.55 (up, +1) -> 0.40 (down, -1) -> 0.60 (up, +1)
    out = tick_rule(_series([0.50, 0.55, 0.40, 0.60]))
    assert out.to_list() == [1, 1, -1, 1]


def test_zero_tick_repeats_last_nonzero_inference():
    # 0.50 (first,+1) -> 0.40 (down,-1) -> 0.40 (zero, repeat -1) -> 0.40 (zero,-1)
    out = tick_rule(_series([0.50, 0.40, 0.40, 0.40]))
    assert out.to_list() == [1, -1, -1, -1]


def test_leading_zero_ticks_fall_back_to_default():
    # No non-zero change has occurred yet -> default +1 carries.
    out = tick_rule(_series([0.50, 0.50, 0.50]))
    assert out.to_list() == [1, 1, 1]


def test_zero_tick_after_uptick_repeats_plus_one():
    # 0.50 (+1) -> 0.60 (up,+1) -> 0.60 (zero, repeat +1) -> 0.55 (down,-1)
    out = tick_rule(_series([0.50, 0.60, 0.60, 0.55]))
    assert out.to_list() == [1, 1, 1, -1]


def test_groups_are_independent():
    # Two separate token series concatenated; each resets to its own first-trade
    # default and never leaks ticks across the group boundary.
    a = _series([0.50, 0.60], group="A")  # [+1, +1]
    b = _series([0.50, 0.40], group="B")  # [+1, -1]
    df = pl.concat([a, b])
    out = tick_rule(df)
    assert out.to_list() == [1, 1, 1, -1]


def test_output_order_matches_input_row_order():
    # Rows supplied out of timestamp order must still return predictions aligned
    # to the INPUT row order (not the internal sort order).
    df = pl.DataFrame(
        {
            "condition_id": ["m"] * 3,
            "asset_id": ["m"] * 3,
            "block_timestamp": [2, 0, 1],  # shuffled
            "seq": [2, 0, 1],
            "p_event": [0.40, 0.50, 0.60],  # ordered series is 0.50->0.60->0.40
        }
    )
    # Ordered: 0.50(+1) -> 0.60(up,+1) -> 0.40(down,-1).
    # Input row order is [ts2=0.40(-1), ts0=0.50(+1), ts1=0.60(+1)].
    assert tick_rule(df).to_list() == [-1, 1, 1]
