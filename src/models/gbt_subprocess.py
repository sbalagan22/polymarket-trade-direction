"""Train the GBT and write its TEST-set predictions, in an ISOLATED process.

Why a subprocess: LightGBM and PyTorch each bring their own OpenMP runtime, and
loading both in one process deadlocks / raises "OMP Error #15" on macOS. The
Phase-3 runner therefore trains the GBT here, in a child process that fully exits
(releasing its OpenMP pool) BEFORE the parent imports torch and trains the CNN.
The parent never imports lightgbm, so the two runtimes never coexist.

This child re-derives the SAME deterministic split as the parent (the whole
pipeline — load, filter, normalize, features, temporal split — is deterministic),
fits the GBT on train, predicts on test, and writes a parquet keyed by ``seq``
(globally unique within the month) with the predicted direction and P(buy). The
parent joins these back onto its own test frame by ``seq``.

Usage (invoked by src/eval/run_phase3.py):
    python -m src.models.gbt_subprocess <output_parquet_path>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

from src.config import Config
from src.data.filters import apply_filters
from src.data.load import load_month
from src.data.normalize import add_normalized
from src.features.build import build_features
from src.models.gbt import train_gbt
from src.models.split import make_split

# IMPORTANT: this child must NEVER import torch. We deliberately do NOT import
# ``src.eval.run_phase3`` (which pulls in src.models.sequence -> torch); loading
# torch's OpenMP runtime alongside LightGBM's segfaults on macOS. The few lines
# of feature assembly are inlined below to keep the import graph torch-free.
_KEY = ["condition_id", "asset_id", "seq"]


def _features_with_time(panel: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Build features + join block_timestamp back (mirrors the parent helper).

    Inlined here so the child does not import the torch-importing runner module.
    Must stay in sync with src.eval.run_phase3._features_with_time so the child
    reproduces the parent's identical deterministic split.
    """
    feats = build_features(panel, cfg)
    out = feats.join(panel.select([*_KEY, "block_timestamp"]), on=_KEY, how="left")
    if out.height != feats.height:
        raise AssertionError("block_timestamp join changed row count (non-unique key?)")
    return out


def main(out_path: str, cfg: Config | None = None) -> None:
    cfg = cfg or Config()
    raw = load_month(cfg)
    filtered, _ = apply_filters(raw, cfg)
    panel = add_normalized(filtered)
    feats = _features_with_time(panel, cfg)
    train_df, test_df, _info = make_split(feats, cfg)

    gbt = train_gbt(train_df, cfg)
    preds = pl.DataFrame(
        {
            "seq": test_df["seq"],
            "gbt_dhat": gbt.predict_direction(test_df).cast(pl.Int8),
            "gbt_pbuy": pl.Series(gbt.predict_proba_buy(test_df)),
        }
    )
    preds.write_parquet(out_path)
    # sidecar with the exact GBT params so the parent can record them in metrics
    # without importing lightgbm itself.
    params_path = out_path.rsplit(".", 1)[0] + ".params.json"
    Path(params_path).write_text(json.dumps(gbt.params))
    print(f"gbt_subprocess: wrote {preds.height:,} test predictions to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m src.models.gbt_subprocess <output_parquet_path>")
    main(sys.argv[1])
