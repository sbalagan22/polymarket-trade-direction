"""Accuracy-by-price-decile figure (Phase 3 -> paper).

Reads outputs/phase3/accuracy_by_decile.csv and writes
outputs/phase3/figures/accuracy_by_decile.png: per-decile test accuracy for the
three direction sources (corrected_tr, gbt, sequence/CNN), showing that the ML
lift holds at every price decile (decile-flatness) rather than concentrating in
one price region.

Presentation-only: reads the saved Phase-3 CSV, touches no model / feature /
split / eval logic. Every plotted number traces to the CSV. Styling matches
src/eval/plot_ablation.py.

Usage:
    python -m src.eval.plot_decile
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import polars as pl

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Config  # noqa: E402

# CSV column -> (display label, colour). "sequence" is the 1D-CNN (Phase 3 name).
_SERIES = {
    "corrected_tr": ("corrected tick rule", "#9aa0a6"),
    "gbt": ("GBT", "#2c6fbb"),
    "sequence": ("CNN", "#d9822b"),
}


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


def plot_decile(df: pl.DataFrame, out_path: Path) -> None:
    deciles = df["decile"].to_list()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for col, (label, color) in _SERIES.items():
        ax.plot(
            deciles,
            df[col].to_list(),
            marker="o",
            ms=5,
            lw=1.8,
            color=color,
            label=label,
            zorder=3,
        )
    ax.set_xticks(deciles)
    ax.set_xlabel("p_event decile (0 = lowest price, 9 = highest)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.45, 0.95)
    ax.axhline(0.50, ls=":", color="#777777", lw=1.2, zorder=2)
    ax.text(0.0, 0.505, "random = 0.50", ha="left", va="bottom", color="#555555", fontsize=9)
    ax.set_title(
        "The ML lift holds at every price decile\n"
        "(GBT and CNN exceed the corrected tick rule across all price levels)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(out_path)
    plt.close(fig)


def run(cfg: Config | None = None) -> Path:
    cfg = cfg or Config()
    phase3 = cfg.outputs_dir.parent / "phase3"
    fig_dir = phase3 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(phase3 / "accuracy_by_decile.csv").sort("decile")
    _style()
    out_path = fig_dir / "accuracy_by_decile.png"
    plot_decile(df, out_path)
    print(f"wrote {out_path}")
    return out_path


if __name__ == "__main__":
    run(Config())
