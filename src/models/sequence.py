"""Small PyTorch 1D-CNN over the trailing trade-tape window (Phase 3).

For each trade t we assemble the trailing window of the last ``W`` trades
(``cfg.seq_window``, default 32) of per-trade numeric features WITHIN the same
(condition_id, asset_id) series, in the locked order, ending at and including t.
Short histories are left-padded with zeros and a mask marks the real timesteps.
A small 1D convolutional network slides over the time axis of that window and a
masked global pool + linear -> sigmoid gives P(buy). The current trade's
direction is never an input — only its observable features — so the leakage
contract matches the GBT. This remains a SEQUENCE model over the trailing tape:
the convolutions read local temporal patterns (runs, accelerations, size bursts)
that the tick rule cannot use — the paper's thesis.

Architecture (all hyperparameters in Config)
--------------------------------------------
  input  : (B, F, W)  — F = len(_SEQ_FEATURES) channels, W = seq_window timesteps
  conv1  : Conv1d(F  -> C, kernel=K, padding=K//2) -> ReLU
  conv2  : Conv1d(C  -> C, kernel=K, padding=K//2) -> ReLU
  pool   : concat[ masked global AVERAGE pool over time ; conv state at the
           CURRENT trade (last timestep) ]  -> (B, 2C)
  head   : Linear(2C -> 1) -> logit -> sigmoid = P(buy)
with C = cfg.seq_channels (48), K = cfg.seq_kernel (5). ``padding=K//2`` keeps the
time length at W; this is "same" padding, NOT a causal/forward leak, because the
WHOLE window is already trailing (ends at trade t) — every convolution input is a
trade <= t in the same market, and the masked pool ignores padded timesteps.

The pool concatenates the time-averaged representation (the SEQUENCE summary) with
the conv state at the last timestep (the CURRENT trade, t). Average-only pooling
dilutes the strong current-trade signal across the window; adding the last-step
state keeps both the local trade and its trailing-tape context — empirically the
best of avg / max / last / avg+last pooling on held-out synthetic data.

Why CNN over GRU: the GRU variant deadlocked on Apple MPS (a known RNN-on-MPS
hang). The CNN trains cleanly and deterministically on CPU at one-month scale and
still captures local sequential structure. Device is forced via ``cfg.seq_device``
(default "cpu"); we do not use PYTORCH_ENABLE_MPS_FALLBACK.

Causality of the window
-----------------------
Window for t = features of trades [t-W+1 .. t] in that market (current-inclusive,
strictly trailing). Built with a per-series shift/gather so no window ever reads
a later trade or another market. The features themselves are already causal
(Phase 2), so the only new causal surface is the windowing, which is trailing by
construction; the masked pool prevents zero-padding from biasing short histories.

Early stopping
--------------
The model trains on the EARLIEST ``1 - cfg.seq_val_frac`` of the TRAIN period and
validates on the latest ``cfg.seq_val_frac`` of the TRAIN period (still strictly
before the test period). Best-val-loss weights are restored. The test set is
never touched during training.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch import nn

from src.config import Config
from src.features.build import FEATURE_COLUMNS, GROUP_KEYS, LABEL

# Sequence features: the numeric/boolean Phase-2 features. ``category`` (string)
# is excluded from the sequence tensor — the sequence model's job is the tape
# dynamics; category is a static market attribute the GBT already exploits.
_SEQ_FEATURES = [c for c in FEATURE_COLUMNS if c != "category"]


def _resolve_device(name: str) -> torch.device:
    """Honor the configured device, falling back to CPU if it is unavailable.

    Default is "cpu" (Config.seq_device) for deterministic, deadlock-free runs.
    "mps"/"cuda" are accepted but fall back to CPU when the backend is missing.
    """
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _feature_array(df: pl.DataFrame) -> np.ndarray:
    """(_SEQ_FEATURES) as a float32 matrix, nulls -> 0.0 (series-start convention).

    The Phase-2 frame has documented nulls on first-in-series rows (dp_event,
    dt_seconds, roll_*). We fill them with 0.0 here — the same neutral value the
    padding uses — and the mask handles padded *timesteps*; within a real
    timestep a null feature is a genuine "no prior" 0.
    """
    filled = df.select(
        [pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0) for c in _SEQ_FEATURES]
    )
    return filled.to_numpy().astype(np.float32)


def _window_index(df: pl.DataFrame, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-trade trailing-window gather indices and validity mask (no features).

    Returns
    -------
    src  : (N, window) int64 — absolute source row for each window timestep,
           clamped to [0, N-1] (padded entries are masked out, so the clamp value
           never reaches the model).
    mask : (N, window) float32 — 1.0 on real timesteps, 0.0 on left-padding.

    For window offset k (0..W-1 from the left), the source timestep is
    ``t - (W-1) + k``; it is REAL iff its distance back from t,
    ``back_from_t = (W-1) - k``, does not exceed this trade's within-series
    position ``pos[t]`` (the count of earlier trades in the same market). So no
    window reaches before its series start or into another market. The caller
    must pass a frame already sorted by the locked key.
    """
    n = df.height
    pos = df.with_columns(_p=pl.int_range(pl.len()).over(GROUP_KEYS))["_p"].to_numpy()
    abs_rows = np.arange(n)
    back_from_t = (window - 1) - np.arange(window)  # (W,)
    src = abs_rows[:, None] - back_from_t[None, :]  # (N, W)
    real = back_from_t[None, :] <= pos[:, None]  # (N, W)
    src_clamped = np.clip(src, 0, n - 1)
    return src_clamped, real.astype(np.float32)


def build_windows(df: pl.DataFrame, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize ALL trailing windows at once (used by tests / small frames).

    Returns (X, mask, y):
      X    : (N, window, F) float32, right-aligned (trade t is the last timestep),
             left-padded with zeros, never crossing a market boundary;
      mask : (N, window) float32, 1.0 on real timesteps;
      y    : (N,) float32, 1.0 if D=+1 else 0.0.

    NOTE: this allocates the full (N, W, F) tensor. The model's fit/predict paths
    build windows PER BATCH via ``_window_index`` instead, to bound memory at
    one-month scale; this convenience builder is for tests and inspection.
    """
    feats = _feature_array(df)  # (N, F)
    src, mask = _window_index(df, window)
    X = feats[src] * mask[:, :, None]  # (N, W, F), padded steps zeroed
    d = df[LABEL].to_numpy()
    y = (d == 1).astype(np.float32)
    return X, mask, y


class _CNNClassifier(nn.Module):
    """Two-layer 1D-CNN over the trailing window + masked global average pool.

    Channels = ``channels`` (Config.seq_channels), kernel = ``kernel``
    (Config.seq_kernel, odd) with ``padding = kernel // 2`` so the time length is
    preserved ("same" padding). Same-padding is safe: the whole window is already
    trailing (it ends at trade t), so a convolution centered near the right edge
    only ever mixes trades <= t of the SAME market; the zero-padding it may touch
    at the window edges is the documented series-start / short-history padding,
    not future data. The final masked average pool excludes padded timesteps so
    short histories are not diluted by zeros.
    """

    def __init__(self, n_features: int, channels: int, kernel: int) -> None:
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(n_features, channels, kernel, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=pad)
        self.act = nn.ReLU()
        # head consumes [avg-pool ; last-timestep] -> 2 * channels.
        self.head = nn.Linear(2 * channels, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F), mask: (B, W). Conv1d wants (B, F, W).
        h = x.transpose(1, 2)  # (B, F, W)
        h = self.act(self.conv1(h))  # (B, C, W)
        h = self.act(self.conv2(h))  # (B, C, W)
        # masked global average pool over the time axis (ignore padded steps).
        m = mask.unsqueeze(1)  # (B, 1, W)
        denom = m.sum(dim=2).clamp_min(1.0)  # (B, 1) — real-timestep count
        avg = (h * m).sum(dim=2) / denom  # (B, C) — sequence summary
        last = h[:, :, -1]  # (B, C) — state at the CURRENT trade (window ends at t)
        pooled = torch.cat([avg, last], dim=1)  # (B, 2C)
        return self.head(pooled).squeeze(-1)  # (B,) logits


class _WindowedData:
    """Lazy, memory-bounded window source for one split.

    Holds only the CHEAP arrays on CPU: the standardized per-trade feature matrix
    (N x F), the gather index (N x W int32), the validity mask (N x W), and the
    target (N,). The full (N, W, F) tensor is NEVER materialized — each minibatch
    builds its own (B, W, F) tensor on the fly and moves only that to the device.
    Bounds peak device memory at batch x W x F, so a ~1.8M-row train slice does
    not allocate a multi-GB window tensor.
    """

    def __init__(
        self,
        feats_std: np.ndarray,  # (N, F) already standardized, padding handled at gather
        src: np.ndarray,  # (N, W) gather index
        mask: np.ndarray,  # (N, W) float32
        y: np.ndarray,  # (N,) float32
        device: torch.device,
    ) -> None:
        self.feats = feats_std.astype(np.float32, copy=False)
        self.src = src.astype(np.int64, copy=False)
        self.mask = mask.astype(np.float32, copy=False)
        self.y = y.astype(np.float32, copy=False)
        self.device = device
        self.n = src.shape[0]

    def batch(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (X, mask) device tensors for the rows in idx."""
        m = self.mask[idx]  # (B, W)
        x = self.feats[self.src[idx]] * m[:, :, None]  # (B, W, F), padded zeroed
        return (
            torch.from_numpy(x).to(self.device),
            torch.from_numpy(m).to(self.device),
        )

    def y_batch(self, idx: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(self.y[idx]).to(self.device)


class SequenceModel:
    """1D-CNN sequence classifier with the project's predict contract."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.device = _resolve_device(self.cfg.seq_device)
        self.net: _CNNClassifier | None = None
        self.n_features_ = len(_SEQ_FEATURES)
        self.feature_names_ = list(_SEQ_FEATURES)
        # Standardization stats fit on TRAIN only (applied to real timesteps).
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None

    # --- internals --------------------------------------------------------
    def _fit_scaler(self, feats: np.ndarray, src: np.ndarray, mask: np.ndarray) -> None:
        """Fit z-score stats over REAL timesteps only (padding excluded)."""
        real_rows = src[mask.astype(bool)]  # absolute source rows that are real
        real = feats[real_rows]  # (n_real, F)
        self._mu = real.mean(axis=0)
        sd = real.std(axis=0)
        self._sd = np.where(sd < 1e-8, 1.0, sd)  # guard constant features

    def _windowed(self, df_sorted: pl.DataFrame, fit_scaler: bool) -> _WindowedData:
        """Build a _WindowedData from a key-sorted frame; optionally fit scaler."""
        feats = _feature_array(df_sorted)  # (N, F) raw
        src, mask = _window_index(df_sorted, self.cfg.seq_window)
        if fit_scaler:
            self._fit_scaler(feats, src, mask)
        feats_std = (feats - self._mu) / self._sd  # standardize per-row feature
        d = df_sorted[LABEL].to_numpy()
        y = (d == 1).astype(np.float32)
        return _WindowedData(feats_std, src, mask, y, self.device)

    # --- public API -------------------------------------------------------
    def fit(self, train_df: pl.DataFrame) -> SequenceModel:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        ordered = train_df.sort(["condition_id", "asset_id", "seq"])
        # Time-ordered train/val split OF THE TRAIN PERIOD (no shuffle, val later).
        n = ordered.height
        by_time = (
            ordered.sort(["block_timestamp", "seq"])
            if "block_timestamp" in ordered.columns
            else ordered
        )
        cut = int(round(n * (1.0 - cfg.seq_val_frac)))
        cut = min(max(cut, 1), n - 1)
        tr_df = by_time.head(cut).sort(["condition_id", "asset_id", "seq"])
        va_df = by_time.tail(n - cut).sort(["condition_id", "asset_id", "seq"])

        tr = self._windowed(tr_df, fit_scaler=True)
        va = self._windowed(va_df, fit_scaler=False)

        self.net = _CNNClassifier(self.n_features_, cfg.seq_channels, cfg.seq_kernel).to(
            self.device
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg.seq_lr)
        loss_fn = nn.BCEWithLogitsLoss()

        best_val = float("inf")
        best_state = None
        bad = 0
        gen = torch.Generator().manual_seed(cfg.seed)
        for _epoch in range(cfg.seq_max_epochs):
            self.net.train()
            perm = torch.randperm(tr.n, generator=gen).numpy()
            for s in range(0, tr.n, cfg.seq_batch_size):
                idx = perm[s : s + cfg.seq_batch_size]
                x, m = tr.batch(idx)
                opt.zero_grad()
                logits = self.net(x, m)
                loss = loss_fn(logits, tr.y_batch(idx))
                loss.backward()
                opt.step()

            val_loss = self._eval_loss(va, loss_fn)
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= cfg.seq_patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _eval_loss(self, data: _WindowedData, loss_fn) -> float:
        self.net.eval()
        total, cnt = 0.0, 0
        for s in range(0, data.n, self.cfg.seq_batch_size):
            idx = np.arange(s, min(s + self.cfg.seq_batch_size, data.n))
            x, m = data.batch(idx)
            logits = self.net(x, m)
            total += float(loss_fn(logits, data.y_batch(idx))) * len(idx)
            cnt += len(idx)
        return total / max(cnt, 1)

    @torch.no_grad()
    def predict_proba_buy(self, df: pl.DataFrame) -> np.ndarray:
        """P(buy) per row, in the INPUT frame's row order."""
        if self.net is None:
            raise RuntimeError("SequenceModel.predict called before fit")
        ordered = df.with_row_index("_orig").sort(["condition_id", "asset_id", "seq"])
        orig = ordered["_orig"].to_numpy()
        data = self._windowed(ordered.drop("_orig"), fit_scaler=False)
        self.net.eval()
        probs = np.empty(data.n, dtype=np.float32)
        for s in range(0, data.n, self.cfg.seq_batch_size):
            idx = np.arange(s, min(s + self.cfg.seq_batch_size, data.n))
            x, m = data.batch(idx)
            logits = self.net(x, m)
            probs[idx] = torch.sigmoid(logits).cpu().numpy()
        # map back to the input order
        out = np.empty(data.n, dtype=np.float32)
        out[orig] = probs
        return out

    def predict_direction(self, df: pl.DataFrame) -> pl.Series:
        p_buy = self.predict_proba_buy(df)
        dhat = np.where(p_buy >= 0.5, 1, -1).astype(np.int8)
        return pl.Series("D_hat", dhat)


def train_sequence(train_df: pl.DataFrame, cfg: Config | None = None) -> SequenceModel:
    """Fit a SequenceModel on the train slice. Convenience entry point."""
    return SequenceModel(cfg).fit(train_df)
