"""Synthetic-data tests for the signed-direction normalization (eq. 1).

Verifies the outcome_seq=2 sign flip and the p_event mapping on hand-built rows
where the correct answer is known by construction.
"""

from __future__ import annotations

import polars as pl

from src.data.normalize import add_normalized


def _row(outcome_seq: int, price: float, taker_direction: str) -> dict:
    return {"outcome_seq": outcome_seq, "price": price, "taker_direction": taker_direction}


def test_p_event_reference_leg_is_price():
    df = pl.DataFrame([_row(1, 0.30, "BUY")])
    assert add_normalized(df)["p_event"][0] == 0.30


def test_p_event_complement_leg_is_one_minus_price():
    df = pl.DataFrame([_row(2, 0.30, "BUY")])
    # outcome_seq=2 leg priced at 0.30 -> event probability 0.70
    assert abs(add_normalized(df)["p_event"][0] - 0.70) < 1e-12


def test_D_reference_leg_buy_is_plus_one():
    # BUY on the reference leg pushes event probability up -> D=+1
    df = pl.DataFrame([_row(1, 0.5, "BUY")])
    assert add_normalized(df)["D"][0] == 1


def test_D_reference_leg_sell_is_minus_one():
    df = pl.DataFrame([_row(1, 0.5, "SELL")])
    assert add_normalized(df)["D"][0] == -1


def test_D_complement_leg_flips_sign():
    # A BUY on the outcome_seq=2 leg is a SELL of the reference event -> D=-1.
    df = pl.DataFrame([_row(2, 0.5, "BUY")])
    assert add_normalized(df)["D"][0] == -1
    # A SELL on the complement leg pushes the reference event up -> D=+1.
    df2 = pl.DataFrame([_row(2, 0.5, "SELL")])
    assert add_normalized(df2)["D"][0] == 1


def test_D_in_valid_set_and_int8():
    df = pl.DataFrame(
        [
            _row(1, 0.2, "BUY"),
            _row(2, 0.8, "SELL"),
            _row(1, 0.9, "SELL"),
            _row(2, 0.1, "BUY"),
        ]
    )
    out = add_normalized(df)
    assert out["D"].dtype == pl.Int8
    assert set(out["D"].to_list()) <= {-1, 1}
