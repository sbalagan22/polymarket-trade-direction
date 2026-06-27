"""Phase-3 runner: train the classifiers, evaluate every direction source.

Execution order (stated in the prompt and enforced here):
  1. load -> filter -> normalize -> build causal features (Phase 1-2 pipeline);
  2. join block_timestamp back onto the feature frame (build_features drops it,
     but the split needs the time axis) — safe because the key is unique;
  3. TEMPORAL SPLIT first (make_split): global time cutoff, train = earliest
     train_frac, test = remainder;
  4. refit the corrected-TR flip map on TRAIN, apply on TEST (same baseline as
     Phase 1, evaluated on the same test set for comparability);
  5. train the GBT on TRAIN;
  6. train the SEQUENCE model on TRAIN (early stop on a tail of TRAIN);
  7. evaluate corrected-TR, GBT, sequence vs ground truth D on TEST;
  8. write outputs/phase3/{metrics.json, accuracy_by_decile.csv,
     accuracy_by_category.csv} and print the comparison + by-decile tables.

Every reported number traces to outputs/phase3/. Temporal split only; clustered
(market-bootstrap) SEs, not IID. D is the label everywhere, never a feature.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from src.baselines.corrected import corrected_tick_rule, fit_flip_map
from src.config import Config
from src.data.filters import apply_filters
from src.data.load import load_month
from src.data.normalize import add_normalized
from src.eval.evaluate import evaluate_sources
from src.features.build import build_features
from src.models.sequence import train_sequence
from src.models.split import make_split

# NOTE: this module deliberately does NOT import lightgbm (src.models.gbt). The
# GBT is trained in an isolated subprocess (src.models.gbt_subprocess) because
# LightGBM and PyTorch each load their own OpenMP runtime and deadlock / raise
# "OMP Error #15" when both live in one process on macOS. Keeping lightgbm out of
# this (the torch-importing) process guarantees the two runtimes never coexist.

# Columns the split / baseline / eval need on the feature frame in addition to
# FEATURE_COLUMNS + key + label. p_event & category are already features;
# block_timestamp and neg_risk are joined from the panel.
_PANEL_EXTRAS = ["block_timestamp"]
_KEY = ["condition_id", "asset_id", "seq"]


def _features_with_time(panel: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Build features and join block_timestamp back from the panel on the key."""
    feats = build_features(panel, cfg)
    time_cols = panel.select([*_KEY, *_PANEL_EXTRAS])
    out = feats.join(time_cols, on=_KEY, how="left")
    if out.height != feats.height:
        raise AssertionError("block_timestamp join changed row count (non-unique key?)")
    return out


def _run_gbt_subprocess(test_df: pl.DataFrame) -> tuple[pl.Series, dict]:
    """Train the GBT in an isolated child process; return (D_hat, params).

    The child writes test predictions keyed by ``seq``; we join them back onto
    ``test_df`` IN ITS ROW ORDER so the returned Series is aligned with every
    other direction source. ``seq`` is globally unique within the month, so the
    join is unambiguous. Raises if the child fails or any test row is unmatched.
    """
    with tempfile.TemporaryDirectory() as tmp:
        pred_path = str(Path(tmp) / "gbt_preds.parquet")
        params_path = pred_path.rsplit(".", 1)[0] + ".params.json"
        result = subprocess.run(
            [sys.executable, "-m", "src.models.gbt_subprocess", pred_path],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "GBT subprocess failed:\n"
                f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
            )
        print(result.stdout.strip())
        preds = pl.read_parquet(pred_path)
        params = json.loads(Path(params_path).read_text())

    # align to test_df row order via a left join on seq
    joined = test_df.select("seq").join(preds, on="seq", how="left")
    if joined["gbt_dhat"].null_count() != 0:
        raise AssertionError("GBT subprocess predictions did not cover every test row")
    return joined["gbt_dhat"].rename("D_hat"), params


def run(cfg: Config | None = None, *, outputs_subdir: str = "phase3") -> dict:
    cfg = cfg or Config()
    out_dir = cfg.outputs_dir.parent / outputs_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 3 — month {cfg.month} ===")

    # 1-2. pipeline + features (+ time axis) --------------------------------
    raw = load_month(cfg)
    filtered, _ = apply_filters(raw, cfg)
    panel = add_normalized(filtered)
    feats = _features_with_time(panel, cfg)
    print(f"feature frame: {feats.height:,} rows x {feats.width} cols")

    # 3. temporal split FIRST ----------------------------------------------
    train_df, test_df, info = make_split(feats, cfg)
    print(
        f"temporal split @ block_timestamp={info.cutoff_timestamp}: "
        f"train={info.train_rows:,} ({info.train_n_markets:,} mkts)  "
        f"test={info.test_rows:,} ({info.test_n_markets:,} mkts)"
    )

    # 4. corrected-TR baseline: refit on train, apply on test ---------------
    flip_map = fit_flip_map(train_df, cfg)
    corr_pred = corrected_tick_rule(test_df, flip_map, cfg)
    print(f"corrected-TR flip map fit on train: {len(flip_map)} bin(s)")

    # 5. GBT (isolated subprocess) -----------------------------------------
    # Trained in a child process that exits before we import torch, so the two
    # OpenMP runtimes never coexist. The child re-derives the identical
    # deterministic split and returns test predictions keyed by seq.
    print("training GBT (isolated subprocess)...")
    gbt_pred, gbt_params = _run_gbt_subprocess(test_df)

    # 6. sequence model -----------------------------------------------------
    print("training sequence model (CNN, CPU)...")
    seq = train_sequence(train_df, cfg)
    seq_pred = seq.predict_direction(test_df)

    # 7. evaluate -----------------------------------------------------------
    source_preds = {
        "corrected_tr": corr_pred,
        "gbt": gbt_pred,
        "sequence": seq_pred,
    }
    results = evaluate_sources(test_df, source_preds, cfg)

    # 8. write outputs ------------------------------------------------------
    metrics = {
        "month": cfg.month,
        "split": info.as_dict(),
        "overall": results["overall"],
        "clustered_se_method": results["clustered_se_method"],
        "n_test_markets": results["n_test_markets"],
        "gbt_params": gbt_params,
        "sequence_params": {
            "architecture": "1d_cnn_2layer_masked_avgpool",
            "window": cfg.seq_window,
            "channels": cfg.seq_channels,
            "kernel": cfg.seq_kernel,
            "batch_size": cfg.seq_batch_size,
            "max_epochs": cfg.seq_max_epochs,
            "lr": cfg.seq_lr,
            "val_frac": cfg.seq_val_frac,
            "patience": cfg.seq_patience,
            "device": str(seq.device),
            "seed": cfg.seed,
        },
        "corrected_tr_flip_bins": sorted(round(b * cfg.bin_width, 4) for b in flip_map),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    results["by_decile"].write_csv(out_dir / "accuracy_by_decile.csv")
    results["by_category"].write_csv(out_dir / "accuracy_by_category.csv")

    _print_tables(results, out_dir)
    return metrics


def _print_tables(results: dict, out_dir) -> None:
    print("\n--- Comparison: source x overall accuracy ± clustered SE (test) ---")
    for name, m in results["overall"].items():
        print(f"  {name:14s}  acc = {m['accuracy']:.4f}  ± {m['clustered_se']:.4f}  (clustered SE)")

    print("\n--- Accuracy by p_event decile (test) ---")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        print(results["by_decile"])

    print(f"\noutputs written to {out_dir}")


if __name__ == "__main__":
    run(Config())
