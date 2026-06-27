"""Writeup figure for Phase-4 downstream recovery (VPIN / OFI).

Reads outputs/phase4/{vpin_recovery.json, ofi_recovery.json, downstream_summary.csv}
and writes outputs/phase4/figures/downstream_recovery.png:

  * Left panel  — Pearson correlation-to-ground-truth for the three classified
    sources (corrected_tr, gbt, cnn), grouped by metric (VPIN, OFI). Higher is
    better; the gap between the ML bars and the corrected-tick-rule bar is the
    headline. The VPIN group is annotated n=751 (>= 5-bucket threshold) and the
    OFI group n=1774, so the differing market samples are explicit.
  * Right panel — MAE-to-ground-truth for the same sources/metrics (lower is
    better), as a companion read on absolute recovery error.

Presentation-only: reads the saved Phase-4 metrics, touches no model / feature /
split / eval logic. Every plotted number traces to the JSON it is read from.
Styling matches src/eval/plot_ablation.py.

Usage:
    python -m src.eval.plot_downstream
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402

from src.config import Config  # noqa: E402

# classified sources in plotting order (ground truth is the target, not a bar)
_SOURCE_ORDER = ["corrected_tr", "gbt", "cnn"]
_SOURCE_LABELS = {
    "corrected_tr": "corrected tick rule",
    "gbt": "GBT",
    "cnn": "CNN",
}
# corrected-TR grey (the classical baseline); GBT / CNN blue shades (the ML wins)
_SOURCE_COLORS = {
    "corrected_tr": "#9aa0a6",
    "gbt": "#2c6fbb",
    "cnn": "#5fa2dd",
}
_METRIC_ORDER = ["vpin", "ofi"]
_METRIC_LABELS = {"vpin": "VPIN", "ofi": "OFI (normalized)"}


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


def _grouped_bars(
    ax,
    recovery: dict[str, dict[str, dict[str, float]]],
    n_markets: dict[str, int],
    stat: str,
    *,
    better: str,
) -> None:
    """One grouped-bar axis: x = metric group, bars = sources, height = stat.

    ``recovery`` maps metric -> source -> {stat: value}. ``n_markets`` maps metric
    -> market count for the group annotation. ``better`` is "higher"/"lower" and
    only sets the y-label sense; bar heights are the raw stat.
    """
    n_src = len(_SOURCE_ORDER)
    group_w = 0.8
    bar_w = group_w / n_src
    centers = range(len(_METRIC_ORDER))

    top = 0.0
    for j, source in enumerate(_SOURCE_ORDER):
        xs = [c - group_w / 2 + bar_w * (j + 0.5) for c in centers]
        heights = [recovery[m][source][stat] for m in _METRIC_ORDER]
        top = max(top, max(heights))
        bars = ax.bar(
            xs,
            heights,
            width=bar_w,
            color=_SOURCE_COLORS[source],
            label=_SOURCE_LABELS[source],
            zorder=3,
        )
        for bar, h in zip(bars, heights, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + top * 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(list(centers))
    # annotate each metric group with its market count (samples differ by metric)
    ax.set_xticklabels(
        [f"{_METRIC_LABELS[m]}\n(n={n_markets[m]:,} markets)" for m in _METRIC_ORDER]
    )
    sense = "higher = better" if better == "higher" else "lower = better"
    label = "Pearson r to ground truth" if stat == "pearson" else "MAE to ground truth"
    ax.set_ylabel(f"{label}  ({sense})")
    ax.set_ylim(0, top * 1.18)


def plot_recovery(vpin: dict, ofi: dict, out_path: Path) -> None:
    recovery = {
        "vpin": vpin["recovery"],
        "ofi": ofi["recovery"],
    }
    n_markets = {"vpin": vpin["n_markets"], "ofi": ofi["n_markets"]}

    fig, (ax_r, ax_e) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    _grouped_bars(ax_r, recovery, n_markets, "pearson", better="higher")
    _grouped_bars(ax_e, recovery, n_markets, "mae", better="lower")
    ax_r.legend(frameon=False, fontsize=9, loc="upper left")
    ax_r.set_title("Correlation to ground-truth metric", fontsize=11, fontweight="bold")
    ax_e.set_title("Mean absolute error to ground truth", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Both ML sources recover VPIN and OFI better than the corrected tick rule\n"
        "CNN leads VPIN; GBT leads OFI (market-level, single month 2025-06)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path)
    plt.close(fig)


def run(cfg: Config | None = None) -> Path:
    cfg = cfg or Config()
    phase4 = cfg.outputs_dir.parent / "phase4"
    fig_dir = phase4 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    vpin = json.loads((phase4 / "vpin_recovery.json").read_text())
    ofi = json.loads((phase4 / "ofi_recovery.json").read_text())

    _style()
    out_path = fig_dir / "downstream_recovery.png"
    plot_recovery(vpin, ofi, out_path)
    print(f"wrote {out_path}")
    return out_path


if __name__ == "__main__":
    run(Config())
