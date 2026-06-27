"""Calibration analysis for the GBT and CNN direction classifiers (Phase 5).

Are the models' predicted P(buy) probabilities calibrated — i.e. do trades the
model calls "70% buy" actually resolve buy ~70% of the time? We measure this on
the EXACT Phase-3 test set with:

  * a reliability curve: bin trades by predicted P(buy) into ``n_bins`` equal-width
    bins on [0,1], plot mean predicted vs empirical buy frequency per bin;
  * Expected Calibration Error (ECE): the trade-count-weighted mean gap between
    predicted and empirical frequency across bins;
  * Brier score: mean squared error of P(buy) against the {0,1} buy outcome.

NO model refitting. Probabilities are RE-EMITTED from models retrained
deterministically on the same train slice (same seed, same params, same split) and
predicted on the same test set — the GBT P(buy) comes from the isolated GBT
subprocess (which already writes ``gbt_pbuy`` keyed by ``seq``), the CNN P(buy)
from the in-process CNN's ``predict_proba_buy``. This reproduces, never re-tunes,
the Phase-3 models (the whole pipeline is deterministic), matching how Phase 4
reproduces the predictions.

Label convention (matches the models): buy outcome = 1 iff true D = +1, else 0.
P(buy) = P(D=+1).

The reliability curve aggregates at the TRADE level; trades within a market are
not independent, so ECE / Brier are DESCRIPTIVE summaries of fit quality, not
inferential statistics with a per-trade IID standard error. This caveat is stated
in the JSON and on the figure.

Outputs:
  outputs/phase5/calibration.json        ECE + Brier for GBT and CNN
  outputs/phase3/figures/calibration.png reliability diagram for both models

Usage:
    python -m src.eval.calibration
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Config  # noqa: E402

_N_BINS = 12  # equal-width reliability bins on [0,1]
_MODEL_COLORS = {"gbt": "#2c6fbb", "cnn": "#d9822b"}
_MODEL_LABELS = {"gbt": "GBT", "cnn": "CNN"}


# --- calibration math ------------------------------------------------------


def reliability_curve(p_buy: np.ndarray, y_buy: np.ndarray, n_bins: int) -> dict[str, np.ndarray]:
    """Equal-width reliability binning of predicted P(buy) vs empirical frequency.

    Returns arrays (one entry per NON-EMPTY bin) of mean predicted probability,
    empirical buy frequency, and trade count. Bins are [0,1] split into ``n_bins``
    equal-width intervals; the rightmost edge (p == 1.0) folds into the last bin.
    """
    p = np.asarray(p_buy, dtype=np.float64)
    y = np.asarray(y_buy, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index 0..n_bins-1; clip the p==1.0 edge into the last bin.
    idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)

    mean_pred, emp_freq, counts = [], [], []
    for b in range(n_bins):
        sel = idx == b
        c = int(sel.sum())
        if c == 0:
            continue
        mean_pred.append(float(p[sel].mean()))
        emp_freq.append(float(y[sel].mean()))
        counts.append(c)
    return {
        "mean_pred": np.array(mean_pred),
        "emp_freq": np.array(emp_freq),
        "count": np.array(counts, dtype=np.int64),
    }


def expected_calibration_error(p_buy: np.ndarray, y_buy: np.ndarray, n_bins: int) -> float:
    """ECE = sum_b (n_b / N) * |mean_pred_b - emp_freq_b| over non-empty bins."""
    curve = reliability_curve(p_buy, y_buy, n_bins)
    n = int(curve["count"].sum())
    if n == 0:
        return float("nan")
    gaps = np.abs(curve["mean_pred"] - curve["emp_freq"])
    weights = curve["count"] / n
    return float((weights * gaps).sum())


def brier_score(p_buy: np.ndarray, y_buy: np.ndarray) -> float:
    """Mean squared error of P(buy) against the {0,1} buy outcome."""
    p = np.asarray(p_buy, dtype=np.float64)
    y = np.asarray(y_buy, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


# --- figure ----------------------------------------------------------------


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
        }
    )


def plot_calibration(
    curves: dict[str, dict[str, np.ndarray]],
    scores: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Reliability diagram for both models with the perfect-calibration diagonal."""
    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.plot([0, 1], [0, 1], ls="--", color="#777777", lw=1.4, zorder=2, label="perfect calibration")

    for model in ("gbt", "cnn"):
        c = curves[model]
        s = scores[model]
        ax.plot(
            c["mean_pred"],
            c["emp_freq"],
            marker="o",
            ms=5,
            color=_MODEL_COLORS[model],
            lw=1.8,
            zorder=3,
            label=f"{_MODEL_LABELS[model]}  (ECE={s['ece']:.4f}, Brier={s['brier']:.4f})",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted P(buy)")
    ax.set_ylabel("Empirical buy frequency")
    ax.set_title(
        "Reliability of predicted P(buy) on the test set\n"
        "(trade-level; descriptive: trades within a market are not independent)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(out_path)
    plt.close(fig)


# --- probability re-emission (no refit) ------------------------------------


def _emit_test_probabilities(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-emit test-set P(buy) for GBT and CNN, aligned to the same true outcome.

    Reproduces the deterministic Phase-3 pipeline (load -> filter -> normalize ->
    features -> temporal split), runs the GBT in its isolated subprocess (reading
    the ``gbt_pbuy`` it already writes, joined by ``seq`` onto the test row order),
    and trains the CNN in-process to call ``predict_proba_buy``. Returns
    (p_gbt, p_cnn, y_buy) all row-aligned to the test set; y_buy = 1 iff D=+1.

    This is the SAME train slice / seed / params as Phase 3 — predictions are
    re-emitted, never re-tuned.
    """
    import subprocess
    import sys
    import tempfile

    import polars as pl

    from src.data.filters import apply_filters
    from src.data.load import load_month
    from src.data.normalize import add_normalized
    from src.eval.run_phase3 import _features_with_time
    from src.models.sequence import train_sequence
    from src.models.split import make_split

    raw = load_month(cfg)
    filtered, _ = apply_filters(raw, cfg)
    panel = add_normalized(filtered)
    feats = _features_with_time(panel, cfg)
    train_df, test_df, _info = make_split(feats, cfg)

    # GBT P(buy): isolated subprocess writes seq -> gbt_pbuy; join onto test order.
    with tempfile.TemporaryDirectory() as tmp:
        pred_path = str(Path(tmp) / "gbt_preds.parquet")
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
    joined = test_df.select("seq").join(preds.select(["seq", "gbt_pbuy"]), on="seq", how="left")
    if joined["gbt_pbuy"].null_count() != 0:
        raise AssertionError("GBT subprocess probabilities did not cover every test row")
    p_gbt = joined["gbt_pbuy"].to_numpy().astype(np.float64)

    # CNN P(buy): in-process, deterministic (same seed/params as Phase 3).
    seq = train_sequence(train_df, cfg)
    p_cnn = seq.predict_proba_buy(test_df).astype(np.float64)

    y_buy = (test_df["D"].to_numpy() == 1).astype(np.float64)
    return p_gbt, p_cnn, y_buy


def run(cfg: Config | None = None, *, n_bins: int = _N_BINS) -> dict:
    cfg = cfg or Config()
    phase3_fig = cfg.outputs_dir.parent / "phase3" / "figures"
    phase3_fig.mkdir(parents=True, exist_ok=True)
    phase5 = cfg.outputs_dir.parent / "phase5"
    phase5.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 5 — calibration — month {cfg.month} ===")
    p_gbt, p_cnn, y_buy = _emit_test_probabilities(cfg)
    print(f"re-emitted P(buy) for {len(y_buy):,} test trades (GBT + CNN), no refit")

    probs = {"gbt": p_gbt, "cnn": p_cnn}
    curves = {m: reliability_curve(p, y_buy, n_bins) for m, p in probs.items()}
    scores = {
        m: {
            "ece": expected_calibration_error(p, y_buy, n_bins),
            "brier": brier_score(p, y_buy),
        }
        for m, p in probs.items()
    }

    _style()
    fig_path = phase3_fig / "calibration.png"
    plot_calibration(curves, scores, fig_path)
    print(f"wrote {fig_path}")

    payload = {
        "month": cfg.month,
        "n_test_trades": int(len(y_buy)),
        "n_bins": n_bins,
        "label_convention": "buy=1 iff true D=+1; P(buy)=P(D=+1)",
        "probabilities": "re-emitted from deterministic Phase-3 reproduction (no refit)",
        "aggregation": "trade-level reliability; ECE/Brier are descriptive (trades "
        "within a market are not independent — no per-trade IID SE)",
        "calibration": {
            m: {"ece": scores[m]["ece"], "brier": scores[m]["brier"]} for m in ("gbt", "cnn")
        },
    }
    (phase5 / "calibration.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {phase5 / 'calibration.json'}")

    print("\n--- Calibration (test set) ---")
    print(f"  {'model':6s}  {'ECE':>8s}  {'Brier':>8s}")
    for m in ("gbt", "cnn"):
        print(f"  {_MODEL_LABELS[m]:6s}  {scores[m]['ece']:8.4f}  {scores[m]['brier']:8.4f}")
    return payload


if __name__ == "__main__":
    run(Config())
