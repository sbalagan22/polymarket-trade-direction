"""Writeup figures for the GBT leakage ablation (Phase 3 diagnostic).

Reads outputs/phase3/ablation_leakage_check.json and writes two PNGs into
outputs/phase3/figures/:

  * ablation_accuracy.png   — test accuracy ± clustered SE for the four feature
    sets (Full, Drop-maker, Maker-only, Drop-run-structure), with reference lines
    at the corrected-TR baseline (0.6536) and at 0.50 (random). Shows that
    maker identity alone is random and that dropping maker or run-structure
    features does not move the result.
  * feature_importance.png  — top-15 LightGBM gain importances, with the
    price-change family (roll_dp_3/5/10, dp_event, p_event) highlighted.

This is a presentation-only module: it reads the saved metrics and does not
touch model, feature, split, or eval logic. The corrected-TR baseline value is
read from outputs/phase3/metrics.json so the reference line traces to a file.

Usage:
    python -m src.eval.plot_ablation
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Config  # noqa: E402

_RANDOM = 0.50
# the price-change family we expect to dominate; highlighted in the importance bar
_PRICE_CHANGE_FAMILY = {"roll_dp_3", "roll_dp_5", "roll_dp_10", "dp_event", "p_event"}

# fixed, readable labels for the four subsets (json key -> display label)
_SUBSET_LABELS = {
    "A_full": "Full\n(22 feat)",
    "B_drop_maker": "Drop maker\n(20 feat)",
    "C_maker_only": "Maker only\n(2 feat)",
    "D_drop_runs": "Drop run-\nstructure (19 feat)",
}
_SUBSET_ORDER = ["A_full", "B_drop_maker", "C_maker_only", "D_drop_runs"]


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


def plot_accuracy(ablation: dict, corrected_tr: float, out_path: Path) -> None:
    subs = ablation["subsets"]
    labels = [_SUBSET_LABELS[k] for k in _SUBSET_ORDER]
    accs = [subs[k]["accuracy"] for k in _SUBSET_ORDER]
    errs = [subs[k]["clustered_se"] for k in _SUBSET_ORDER]
    # full / drop-* are the "real" models (blue); maker-only is the null (grey)
    colors = ["#2c6fbb" if k != "C_maker_only" else "#9aa0a6" for k in _SUBSET_ORDER]

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    x = range(len(labels))
    bars = ax.bar(x, accs, yerr=errs, capsize=4, color=colors, width=0.62, zorder=3)

    ax.axhline(corrected_tr, ls="--", color="#d9822b", lw=1.6, zorder=2)
    ax.axhline(_RANDOM, ls=":", color="#777777", lw=1.4, zorder=2)
    ax.text(len(labels) - 0.45, corrected_tr + 0.006, f"corrected tick rule = {corrected_tr:.4f}",
            ha="right", va="bottom", color="#b5660f", fontsize=9)
    ax.text(len(labels) - 0.45, _RANDOM + 0.006, "random = 0.50",
            ha="right", va="bottom", color="#555555", fontsize=9)

    for bar, acc in zip(bars, accs, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.012, f"{acc:.4f}",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Test accuracy (± market-clustered SE)")
    ax.set_ylim(0.45, 0.90)
    ax.set_title(
        "Maker identity alone is random; the GBT result survives\n"
        "dropping maker or run-structure features",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_importance(ablation: dict, out_path: Path) -> None:
    imps = ablation["full_model_top15_gain_importance"]
    # largest at the top of a horizontal bar chart
    names = [d["feature"] for d in imps][::-1]
    gains = [d["gain"] for d in imps][::-1]
    colors = ["#2c6fbb" if n in _PRICE_CHANGE_FAMILY else "#b8c4d6" for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    y = range(len(names))
    ax.barh(y, gains, color=colors, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.set_xlabel("LightGBM importance (total gain)")
    ax.set_title(
        "Recent price-change features dominate the GBT\n"
        "(roll_dp_3/5/10, dp_event, p_event highlighted)",
        fontsize=12, fontweight="bold",
    )
    # de-clutter the x axis: millions
    ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
    fig.savefig(out_path)
    plt.close(fig)


def run(cfg: Config | None = None) -> tuple[Path, Path]:
    cfg = cfg or Config()
    phase3 = cfg.outputs_dir.parent / "phase3"
    fig_dir = phase3 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ablation = json.loads((phase3 / "ablation_leakage_check.json").read_text())
    metrics = json.loads((phase3 / "metrics.json").read_text())
    corrected_tr = metrics["overall"]["corrected_tr"]["accuracy"]

    _style()
    acc_path = fig_dir / "ablation_accuracy.png"
    imp_path = fig_dir / "feature_importance.png"
    plot_accuracy(ablation, corrected_tr, acc_path)
    plot_importance(ablation, imp_path)

    print(f"wrote {acc_path}")
    print(f"wrote {imp_path}")
    return acc_path, imp_path


if __name__ == "__main__":
    run(Config())
