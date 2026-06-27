"""LightGBM gradient-boosted-tree direction classifier (Phase 3).

Trains a binary classifier to predict the signed taker direction
``D in {+1, -1}`` from the Phase-2 causal tape features ONLY. ``D`` is the label,
never an input: ``feature_matrix`` explicitly excludes the label and the key, and
the leakage test asserts that.

Label mapping: D = +1 (BUY on the event axis) -> class 1; D = -1 -> class 0.
``predict`` returns P(buy) = P(class 1); ``predict_direction`` thresholds at 0.5
back to {+1, -1}.

Categorical handling: ``category`` is passed as LightGBM's NATIVE categorical
feature (cast to polars Categorical -> pandas ``category`` dtype, declared via
``categorical_feature``). This avoids a wide one-hot and lets LightGBM split on
category groupings directly. ``neg_risk_flag`` / ``maker_is_top`` are booleans
used as 0/1 numerics.

No hyperparameter search: fixed sensible defaults from Config (stated there and
echoed in ``params``), one fixed seed. This is a baseline-above-baseline.
"""

from __future__ import annotations

# Resolve macOS @rpath/libomp.dylib for the LightGBM C library BEFORE importing
# lightgbm. ensure_libomp() patches the venv copy in place (idempotent, no-op off
# macOS); it MUST run first, so this is a deliberate non-top import order.
from src.models._ompfix import ensure_libomp

ensure_libomp()

import lightgbm as lgb  # noqa: E402  (must follow ensure_libomp())
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.config import Config  # noqa: E402
from src.features.build import FEATURE_COLUMNS, LABEL  # noqa: E402

# The single categorical feature; everything else in FEATURE_COLUMNS is numeric
# or boolean. Booleans are fine as numerics for LightGBM.
_CATEGORICAL = ["category"]
_NUMERIC = [c for c in FEATURE_COLUMNS if c not in _CATEGORICAL]


def feature_matrix(df: pl.DataFrame):
    """Return (X, feature_names) for LightGBM from a feature frame.

    X is a pandas DataFrame with ``category`` as a pandas ``category`` dtype and
    all other FEATURE_COLUMNS as numerics/booleans. The LABEL and the key are
    NEVER included — this is the leakage boundary the test guards.
    """
    if LABEL in FEATURE_COLUMNS:  # defensive: should never happen
        raise AssertionError("LABEL leaked into FEATURE_COLUMNS")
    pdf = df.select(FEATURE_COLUMNS).to_pandas()
    pdf[_CATEGORICAL[0]] = pdf[_CATEGORICAL[0]].astype("category")
    return pdf, list(FEATURE_COLUMNS)


def _labels_to_binary(df: pl.DataFrame) -> np.ndarray:
    """D in {+1,-1} -> y in {1,0}. Asserts the label is exactly signed-binary."""
    d = df[LABEL].to_numpy()
    uniq = set(np.unique(d).tolist())
    if not uniq <= {1, -1}:
        raise ValueError(f"label D must be in {{+1,-1}}; saw {sorted(uniq)}")
    return (d == 1).astype(np.int8)


def gbt_params(cfg: Config) -> dict:
    """The exact, fixed LightGBM params (no search). Echoed into metrics.json."""
    return {
        "objective": "binary",
        "n_estimators": cfg.gbt_n_estimators,
        "learning_rate": cfg.gbt_learning_rate,
        "num_leaves": cfg.gbt_num_leaves,
        "max_depth": cfg.gbt_max_depth,
        "min_child_samples": cfg.gbt_min_child_samples,
        "subsample": cfg.gbt_subsample,
        "subsample_freq": 1,  # required for subsample (bagging) to take effect
        "colsample_bytree": cfg.gbt_colsample_bytree,
        "random_state": cfg.seed,
        "n_jobs": -1,
        "verbose": -1,
    }


class GBTModel:
    """Thin wrapper around an LGBMClassifier with the project's I/O contract."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.params = gbt_params(self.cfg)
        self.model = lgb.LGBMClassifier(**self.params)
        self.feature_names_: list[str] | None = None

    def fit(self, train_df: pl.DataFrame) -> GBTModel:
        X, names = feature_matrix(train_df)
        y = _labels_to_binary(train_df)
        self.model.fit(X, y, categorical_feature=_CATEGORICAL)
        self.feature_names_ = names
        return self

    def predict_proba_buy(self, df: pl.DataFrame) -> np.ndarray:
        """P(buy) = P(D=+1) for each row, in the frame's row order."""
        X, _ = feature_matrix(df)
        # class order is sorted -> [0, 1]; P(class 1) is column 1.
        return self.model.predict_proba(X)[:, 1]

    def predict_direction(self, df: pl.DataFrame) -> pl.Series:
        """Predicted D in {+1,-1}, thresholding P(buy) at 0.5."""
        p_buy = self.predict_proba_buy(df)
        dhat = np.where(p_buy >= 0.5, 1, -1).astype(np.int8)
        return pl.Series("D_hat", dhat)


def train_gbt(train_df: pl.DataFrame, cfg: Config | None = None) -> GBTModel:
    """Fit a GBTModel on the train slice. Convenience entry point."""
    return GBTModel(cfg).fit(train_df)
