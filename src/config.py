"""Phase-1 configuration: a single frozen Config dataclass.

Only the knobs Phase 1 actually uses (data download, filters, baselines,
temporal split). No model/downstream config — those arrive with later phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repo root = parent of src/. Keeps paths stable regardless of CWD.
_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    # --- Data source -------------------------------------------------------
    hf_repo: str = "TimeSeventeen/Polymarket-v1"
    month: str = "2025-06"  # YYYY-MM, the single development month

    # --- Filters (match Qin & Yang, arXiv:2606.04217) ----------------------
    min_trades_per_market: int = 30
    # Two taker router/relayer addresses; matched by address prefix. Their
    # removal drops ~53% of the nominal tape. Prefixes confirmed against the
    # loaded month in filters.py.
    relayer_prefixes: tuple[str, ...] = ("0x4bfb", "0xc5d5")

    # --- Baselines / split -------------------------------------------------
    bin_width: float = 0.01  # price-bin width on the [0,1] event-prob axis
    train_frac: float = 0.70  # earliest 70% (time-ordered) is the fit slice

    # --- Features (Phase 2) ------------------------------------------------
    # A maker is flagged "top" once its expanding cumulative volume share (over
    # all trades strictly before the current one, in the locked order) exceeds
    # this. Concentration finding: a few makers carry most volume.
    maker_top_share_threshold: float = 0.01

    # --- Models (Phase 3) --------------------------------------------------
    seed: int = 17  # fixed seed for every stochastic step (GBT, torch, bootstrap)

    # GBT (LightGBM). Sensible fixed defaults; NO hyperparameter search — this is
    # a baseline-above-baseline, not a Kaggle entry.
    gbt_n_estimators: int = 300
    gbt_learning_rate: float = 0.05
    gbt_num_leaves: int = 63
    gbt_max_depth: int = -1  # no limit; num_leaves controls complexity
    gbt_min_child_samples: int = 100
    gbt_subsample: float = 0.8
    gbt_colsample_bytree: float = 0.8

    # Sequence model: a small 1D-CNN over the trailing trade-tape window.
    # Device is FORCED to CPU by default: the RNN/GRU variant deadlocked on
    # Apple MPS (a known RNN-on-MPS hang), and a small CNN trains fine on CPU at
    # one-month scale. We do NOT rely on PYTORCH_ENABLE_MPS_FALLBACK; CPU runs
    # cleanly and deterministically with the fixed seed.
    seq_device: str = "cpu"  # "cpu" | "mps" | "cuda" — keep "cpu" for stability
    seq_window: int = 32  # trailing trades per example (W)
    seq_channels: int = 48  # Conv1d channel count (both conv layers)
    seq_kernel: int = 5  # Conv1d kernel size (odd -> symmetric padding)
    seq_batch_size: int = 512
    seq_max_epochs: int = 30  # cap for local runtime; early stopping halts sooner
    seq_lr: float = 2e-3
    seq_val_frac: float = 0.15  # held-out slice OF THE TRAIN PERIOD for early stop
    seq_patience: int = 3  # early-stopping patience (epochs without val gain)

    # Evaluation.
    n_price_deciles: int = 10
    n_bootstrap: int = 1000  # block (market-clustered) bootstrap resamples for SE

    # --- Downstream microstructure (Phase 4) -------------------------------
    # VPIN: equal-VOLUME buckets of this notional (USDC). Buckets are formed per
    # market in tape order; a market needs >= vpin_n_buckets full buckets to get a
    # VPIN (else dropped — too short to form the rolling window). VPIN per market =
    # mean bucket order-imbalance over its full buckets.
    vpin_bucket_usdc: float = 1000.0  # notional per equal-volume bucket
    vpin_n_buckets: int = 5  # min full buckets required; rolling-mean window N
    # OFI window = the whole per-market test period (one OFI per market =
    # sum(D * usdc_amount) over all its test trades). Stated explicitly; there is
    # no rolling sub-window (market-level aggregation, not bucket-level IID).
    ofi_window: str = "full_market_test_period"

    # --- Paths -------------------------------------------------------------
    data_dir: Path = field(default=_ROOT / "data")
    outputs_dir: Path = field(default=_ROOT / "outputs" / "phase1")

    def __post_init__(self) -> None:
        # Runtime dirs are gitignored; create them on demand so writes never
        # fail. frozen=True blocks normal assignment, so mkdir only.
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
