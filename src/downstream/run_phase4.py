"""Phase-4 runner: recompute VPIN and OFI under four direction sources on the
EXACT Phase-3 test set, and measure how well each classified source recovers the
ground-truth metric.

No model refitting beyond reproducing the identical deterministic Phase-3
artifacts: the whole pipeline (load -> filter -> normalize -> features -> temporal
split) is deterministic, so re-deriving it here yields the SAME test set, and the
SAME GBT / CNN / corrected-TR predictions as Phase 3 (same seed, same params, same
split). We assemble the four direction series, persist them aligned by
(condition_id, asset_id, seq), then compute every downstream metric off that one
persisted frame so all metrics read the identical trade universe.

Execution order:
  1. reproduce the Phase-3 test set (deterministic pipeline + split);
  2. assemble four aligned direction series:
       ground_truth (true D), corrected_tr (flip map refit on train, applied on
       test), gbt (isolated subprocess), cnn (in-process);
  3. persist outputs/phase4/direction_sources.parquet;
  4. VPIN per market under each source; OFI per market under each source;
  5. recovery vs ground truth (Pearson, Spearman, MAE, bias), market-level;
  6. write outputs/phase4/{vpin_recovery.json, ofi_recovery.json,
     downstream_summary.csv} and print the summary tables.

Reuses src.eval.run_phase3 helpers (_features_with_time, _run_gbt_subprocess) so
the test set and GBT path are byte-identical to Phase 3. The GBT trains in an
isolated subprocess (LightGBM/torch OpenMP collision); the CNN trains in-process.
"""

from __future__ import annotations

import json

import polars as pl

from src.baselines.corrected import corrected_tick_rule, fit_flip_map
from src.config import Config
from src.data.filters import apply_filters
from src.data.load import load_month
from src.data.normalize import add_normalized
from src.downstream.evaluate_downstream import recovery_metrics, summarize
from src.downstream.ofi import ofi_all_sources
from src.downstream.vpin import vpin_all_sources
from src.eval.run_phase3 import _features_with_time, _run_gbt_subprocess
from src.models.sequence import train_sequence
from src.models.split import make_split

_KEY = ["condition_id", "asset_id", "seq"]
# direction-source name -> the D column it lives in on the persisted frame
_DIR_COLS = {
    "ground_truth": "D_ground_truth",
    "corrected_tr": "D_corrected_tr",
    "gbt": "D_gbt",
    "cnn": "D_cnn",
}
# classified sources scored against ground truth (ground truth excluded)
_CLASSIFIED = ["corrected_tr", "gbt", "cnn"]


def assemble_direction_sources(cfg: Config) -> tuple[pl.DataFrame, dict]:
    """Reproduce the Phase-3 test set and attach the four aligned direction series.

    Returns (frame, split_info_dict). The frame carries the key, the metric inputs
    (usdc_amount, p_event), and one D column per source, all row-aligned.
    """
    raw = load_month(cfg)
    filtered, _ = apply_filters(raw, cfg)
    panel = add_normalized(filtered)
    feats = _features_with_time(panel, cfg)
    train_df, test_df, info = make_split(feats, cfg)

    # ground truth + corrected-TR (pure polars; no torch/lightgbm here)
    flip_map = fit_flip_map(train_df, cfg)
    corr = corrected_tick_rule(test_df, flip_map, cfg)

    # GBT via isolated subprocess (returns D_hat aligned to test_df row order)
    gbt_dhat, _gbt_params = _run_gbt_subprocess(test_df)

    # CNN in-process
    seq = train_sequence(train_df, cfg)
    cnn_dhat = seq.predict_direction(test_df)

    frame = test_df.select([*_KEY, "usdc_amount", "p_event", "block_timestamp"]).with_columns(
        D_ground_truth=test_df["D"].cast(pl.Int8),
        D_corrected_tr=corr.cast(pl.Int8),
        D_gbt=gbt_dhat.cast(pl.Int8),
        D_cnn=cnn_dhat.cast(pl.Int8),
    )
    return frame, info.as_dict()


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    out_dir = cfg.outputs_dir.parent / "phase4"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 4 — downstream VPIN/OFI recovery — month {cfg.month} ===")

    # 1-3. assemble + persist the four aligned direction series ---------------
    frame, split_info = assemble_direction_sources(cfg)
    src_path = out_dir / "direction_sources.parquet"
    frame.write_parquet(src_path)
    print(
        f"direction sources: {frame.height:,} trades / "
        f"{frame['condition_id'].n_unique():,} markets -> {src_path.name}"
    )

    # 4. per-market VPIN and OFI under each source ---------------------------
    vpin_wide = vpin_all_sources(frame, _DIR_COLS, cfg)
    ofi_wide = ofi_all_sources(frame, _DIR_COLS, cfg)
    print(
        f"VPIN markets (>= {cfg.vpin_n_buckets} buckets @ "
        f"{cfg.vpin_bucket_usdc:.0f} USDC): {vpin_wide.height:,}    "
        f"OFI markets: {ofi_wide.height:,}"
    )

    # 5. recovery vs ground truth (market-level) ----------------------------
    vpin_stats = recovery_metrics(
        vpin_wide, "vpin_ground_truth", {s: f"vpin_{s}" for s in _CLASSIFIED}
    )
    # OFI: evaluate the scale-free normalized OFI (raw OFI is dominated by a few
    # whale markets; ofi_norm in [-1,1] makes the cross-market comparison fair).
    ofi_stats = recovery_metrics(
        ofi_wide, "ofi_norm_ground_truth", {s: f"ofi_norm_{s}" for s in _CLASSIFIED}
    )

    # 6. write outputs ------------------------------------------------------
    vpin_payload = {
        "month": cfg.month,
        "split": split_info,
        "metric": "vpin",
        "construction": {
            "bucket_usdc": cfg.vpin_bucket_usdc,
            "n_buckets_window": cfg.vpin_n_buckets,
            "definition": "per-market mean bucket order-imbalance over full volume buckets",
            "aggregation": "market-level (one VPIN per condition_id); not bucket-IID",
        },
        "n_markets": vpin_wide.height,
        "recovery": vpin_stats,
        "verdict": _plain_verdict(vpin_stats, "VPIN"),
    }
    ofi_payload = {
        "month": cfg.month,
        "split": split_info,
        "metric": "ofi",
        "construction": {
            "window": cfg.ofi_window,
            "definition": "ofi = sum(D * usdc_amount) per market; ofi_norm = ofi / total volume",
            "evaluated_on": "ofi_norm (scale-free, in [-1,1])",
            "aggregation": "market-level (one OFI per condition_id); not bucket-IID",
        },
        "n_markets": ofi_wide.height,
        "recovery": ofi_stats,
        "verdict": _plain_verdict(ofi_stats, "OFI"),
    }
    (out_dir / "vpin_recovery.json").write_text(json.dumps(vpin_payload, indent=2))
    (out_dir / "ofi_recovery.json").write_text(json.dumps(ofi_payload, indent=2))

    summary = pl.concat([summarize(vpin_stats, "vpin"), summarize(ofi_stats, "ofi")])
    summary.write_csv(out_dir / "downstream_summary.csv")

    _print_tables(vpin_payload, ofi_payload, summary, out_dir)
    return {"vpin": vpin_payload, "ofi": ofi_payload}


def _plain_verdict(stats: dict, metric: str) -> str:
    base = stats["corrected_tr"]["pearson"]
    msgs = []
    for ml in ("gbt", "cnn"):
        d = stats[ml]["pearson"] - base
        rel = "better" if d > 0 else "worse"
        msgs.append(f"{ml} tracks ground-truth {metric} {rel} than corrected_tr (Pearson {d:+.4f})")
    return "; ".join(msgs)


def _print_tables(vpin_payload, ofi_payload, summary, out_dir) -> None:
    print("\n--- Downstream recovery: source x metric (vs ground-truth target) ---")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        print(summary)
    print("\nVPIN verdict:", vpin_payload["verdict"])
    print("OFI  verdict:", ofi_payload["verdict"])
    print(f"\noutputs written to {out_dir}")


if __name__ == "__main__":
    run(Config())
