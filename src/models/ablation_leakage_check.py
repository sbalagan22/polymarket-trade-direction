"""DIAGNOSTIC (not a pipeline stage): is the GBT's headline accuracy driven by
tape/sequence structure, or by maker identity acting as a label proxy?

Trains the SAME LightGBM (same params, same temporal split, same TEST set) under
four feature subsets and reports test accuracy ± market-clustered SE for each,
plus the full-model top-15 gain importances:

  A. full         — all FEATURE_COLUMNS (must reproduce the 0.8175 baseline)
  B. drop_maker   — A minus {maker_cum_share, maker_is_top}
  C. maker_only   — {maker_cum_share, maker_is_top} as the sole inputs
  D. drop_runs    — A minus {zero_tick_run, signed_dp_run, trades_since_price_change}

This module imports lightgbm but NOT torch, so all four fits run safely in one
process (the torch+lightgbm OpenMP collision only bites when both load). It does
not change features, models, split, or eval logic — it reuses them and just
varies which columns go into the GBT.

Usage:
    python -m src.models.ablation_leakage_check
Writes outputs/phase3/ablation_leakage_check.json and prints a plain summary.
"""

from __future__ import annotations

# Same macOS libomp fix + import-order contract as gbt.py.
from src.models._ompfix import ensure_libomp

ensure_libomp()

import json  # noqa: E402

import lightgbm as lgb  # noqa: E402  (must follow ensure_libomp())
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.config import Config  # noqa: E402
from src.data.filters import apply_filters  # noqa: E402
from src.data.load import load_month  # noqa: E402
from src.data.normalize import add_normalized  # noqa: E402
from src.eval.evaluate import accuracy, clustered_se  # noqa: E402
from src.features.build import FEATURE_COLUMNS, LABEL, build_features  # noqa: E402
from src.models.gbt import _labels_to_binary, gbt_params  # noqa: E402

_MAKER = ["maker_cum_share", "maker_is_top"]
_RUNS = ["zero_tick_run", "signed_dp_run", "trades_since_price_change"]

# The four feature subsets (column name lists drawn from FEATURE_COLUMNS).
SUBSETS: dict[str, list[str]] = {
    "A_full": list(FEATURE_COLUMNS),
    "B_drop_maker": [c for c in FEATURE_COLUMNS if c not in _MAKER],
    "C_maker_only": list(_MAKER),
    "D_drop_runs": [c for c in FEATURE_COLUMNS if c not in _RUNS],
}


def _feature_matrix(df: pl.DataFrame, cols: list[str]):
    """(X, names) for an arbitrary feature-column subset; ``category`` (if kept)
    cast to pandas category for native LightGBM handling. Mirrors gbt.py's
    contract but for a configurable column list. LABEL/key never included."""
    if LABEL in cols:  # defensive
        raise AssertionError("LABEL leaked into feature subset")
    pdf = df.select(cols).to_pandas()
    if "category" in cols:
        pdf["category"] = pdf["category"].astype("category")
    return pdf, list(cols)


def _fit_predict(train_df, test_df, cols, cfg):
    """Fit the SAME GBT on a column subset; return (D_hat test, fitted model)."""
    cat = ["category"] if "category" in cols else None
    Xtr, _ = _feature_matrix(train_df, cols)
    ytr = _labels_to_binary(train_df)
    model = lgb.LGBMClassifier(**gbt_params(cfg))
    model.fit(Xtr, ytr, categorical_feature=cat if cat else "auto")
    Xte, _ = _feature_matrix(test_df, cols)
    p_buy = model.predict_proba(Xte)[:, 1]
    dhat = pl.Series("D_hat", np.where(p_buy >= 0.5, 1, -1).astype(np.int8))
    return dhat, model


def _features_with_time(panel, cfg):
    """Build features + join block_timestamp back (mirror of run_phase3)."""
    feats = build_features(panel, cfg)
    key = ["condition_id", "asset_id", "seq"]
    out = feats.join(panel.select([*key, "block_timestamp"]), on=key, how="left")
    if out.height != feats.height:
        raise AssertionError("block_timestamp join changed row count")
    return out


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config()
    # Local import so this diagnostic stays torch-free at module load; make_split
    # is torch-free anyway, kept here for symmetry with the runner.
    from src.models.split import make_split

    out_dir = cfg.outputs_dir.parent / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== GBT leakage ablation — month {cfg.month} ===")
    raw = load_month(cfg)
    filtered, _ = apply_filters(raw, cfg)
    panel = add_normalized(filtered)
    feats = _features_with_time(panel, cfg)
    train_df, test_df, info = make_split(feats, cfg)
    print(
        f"temporal split @ block_timestamp={info.cutoff_timestamp}: "
        f"train={info.train_rows:,}  test={info.test_rows:,} "
        f"({info.test_n_markets:,} test mkts)"
    )

    true_d = test_df[LABEL]
    cluster_ids = test_df["condition_id"].to_numpy()

    results: dict[str, dict] = {}
    full_model = None
    for key, cols in SUBSETS.items():
        print(f"training GBT [{key}] on {len(cols)} feature(s)...")
        dhat, model = _fit_predict(train_df, test_df, cols, cfg)
        if key == "A_full":
            full_model = model
        corr = (true_d.to_numpy() == dhat.to_numpy()).astype(np.float64)
        results[key] = {
            "features": cols,
            "n_features": len(cols),
            "accuracy": accuracy(true_d, dhat),
            "clustered_se": clustered_se(corr, cluster_ids, cfg.n_bootstrap, cfg.seed),
        }
        print(f"  acc = {results[key]['accuracy']:.4f}  ± {results[key]['clustered_se']:.4f}")

    # full-model top-15 gain importances
    gains = full_model.booster_.feature_importance(importance_type="gain")
    names = full_model.booster_.feature_name()
    order = np.argsort(gains)[::-1][:15]
    importances = [
        {"feature": names[i], "gain": float(gains[i])} for i in order
    ]

    payload = {
        "month": cfg.month,
        "split": info.as_dict(),
        "gbt_params": gbt_params(cfg),
        "clustered_se_method": (
            f"block (cluster) bootstrap over condition_id, {cfg.n_bootstrap} "
            f"resamples, trade-weighted accuracy, seed={cfg.seed}"
        ),
        "subsets": results,
        "full_model_top15_gain_importance": importances,
    }
    (out_dir / "ablation_leakage_check.json").write_text(json.dumps(payload, indent=2))

    _print_summary(results, importances, out_dir)
    return payload


def _print_summary(results, importances, out_dir) -> None:
    a = results["A_full"]
    b = results["B_drop_maker"]
    c = results["C_maker_only"]
    d = results["D_drop_runs"]
    print("\n--- GBT leakage ablation: test accuracy ± clustered SE ---")
    for key in ("A_full", "B_drop_maker", "C_maker_only", "D_drop_runs"):
        r = results[key]
        print(
            f"  {key:14s} ({r['n_features']:2d} feat)  "
            f"{r['accuracy']:.4f} ± {r['clustered_se']:.4f}"
        )

    print("\n--- Plain-language summary (no interpretation) ---")
    print(
        f"A vs B (dropping maker features): {a['accuracy']:.4f} -> {b['accuracy']:.4f} "
        f"(delta {b['accuracy'] - a['accuracy']:+.4f})"
    )
    print(
        f"C (maker features ALONE): {c['accuracy']:.4f} ± {c['clustered_se']:.4f}"
    )
    print(
        f"A vs D (dropping run-structure features): {a['accuracy']:.4f} -> {d['accuracy']:.4f} "
        f"(delta {d['accuracy'] - a['accuracy']:+.4f})"
    )

    print("\n--- Full model: top-15 features by gain ---")
    for rank, imp in enumerate(importances, 1):
        print(f"  {rank:2d}. {imp['feature']:28s} {imp['gain']:,.1f}")

    print(f"\nwritten to {out_dir / 'ablation_leakage_check.json'}")


if __name__ == "__main__":
    run(Config())
