"""Leakage guard: no baseline may read the label (taker_direction or D) as input.

Two complementary checks, run for every baseline classifier:

  1. Source check — the baseline's source module never references
     'taker_direction' or the standalone label column 'D' outside of comments.
     (The corrected rule's fit step DOES read D, but only to FIT the flip map on
     the train slice; its eval-time predictor corrected_tick_rule does not.)

  2. Invariance check — permuting / corrupting the label columns leaves the
     baseline's predictions bit-identical. A classifier that secretly used the
     label could not be invariant to scrambling it.

This file must pass before any model trains (CLAUDE.md).
"""

from __future__ import annotations

import ast
from pathlib import Path

import polars as pl

from src.baselines.bvc import bvc
from src.baselines.corrected import corrected_tick_rule, fit_flip_map
from src.baselines.tick_rule import tick_rule
from src.config import Config

_SRC = Path(__file__).resolve().parent.parent / "src" / "baselines"


def _synthetic_panel() -> pl.DataFrame:
    """A small multi-market panel with the columns baselines may legitimately
    read (p_event, usdc_amount, ordering keys) plus the labels to scramble."""
    rows = []
    for mkt in ("A", "B", "C"):
        prices = [0.50, 0.55, 0.55, 0.40, 0.45, 0.45, 0.60, 0.30]
        for i, p in enumerate(prices):
            rows.append(
                {
                    "condition_id": mkt,
                    "asset_id": mkt,
                    "block_timestamp": i,
                    "seq": i,
                    "p_event": p,
                    "usdc_amount": 100.0 + 10 * i,
                    "outcome_seq": 1,
                    "taker_direction": "BUY" if i % 2 == 0 else "SELL",
                    "D": pl.Series([1 if i % 2 == 0 else -1])[0],
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("D").cast(pl.Int8))


def _scramble_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Reverse both label columns; predictions must not move if leakage-free."""
    return df.with_columns(
        taker_direction=pl.col("taker_direction").reverse(),
        D=(-pl.col("D")).cast(pl.Int8),
    )


# --- 1. Source-level check -------------------------------------------------


def _label_reads_outside_comments(path: Path) -> set[str]:
    """Return label tokens referenced as string literals in the AST (i.e. real
    column reads like pl.col('taker_direction')), ignoring comments/docstrings."""
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in {"taker_direction", "D"}:
                found.add(node.value)
    return found


def test_tick_rule_source_has_no_label_reads():
    assert _label_reads_outside_comments(_SRC / "tick_rule.py") == set()


def test_bvc_source_has_no_label_reads():
    assert _label_reads_outside_comments(_SRC / "bvc.py") == set()


def test_corrected_eval_predictor_has_no_label_reads_except_fit():
    # corrected.py legitimately reads 'D' to FIT the flip map on the train slice.
    # We assert it reads ONLY 'D' (for fitting) and never 'taker_direction'.
    reads = _label_reads_outside_comments(_SRC / "corrected.py")
    assert "taker_direction" not in reads


# --- 2. Behavioral invariance check ----------------------------------------


def test_tick_rule_invariant_to_label_scramble():
    df = _synthetic_panel()
    assert tick_rule(df).to_list() == tick_rule(_scramble_labels(df)).to_list()


def test_bvc_invariant_to_label_scramble():
    df = _synthetic_panel()
    assert bvc(df).to_list() == bvc(_scramble_labels(df)).to_list()


def test_corrected_eval_invariant_to_eval_label_scramble():
    # The flip map is fit on a fixed fit slice; scrambling the EVAL labels must
    # not change eval-time predictions (eval never reads its own labels).
    cfg = Config()
    panel = _synthetic_panel()
    flip_map = fit_flip_map(panel, cfg)
    base = corrected_tick_rule(panel, flip_map, cfg)
    scrambled = corrected_tick_rule(_scramble_labels(panel), flip_map, cfg)
    assert base.to_list() == scrambled.to_list()
