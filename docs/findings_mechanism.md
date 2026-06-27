# Findings: the mechanism behind the trade-direction classifier

**Status:** locked interpretation for the Phase 6 writeup. Every number here traces
to a file in `outputs/phase3/`. This note exists so the paper frames the result
honestly — what the model actually exploits, what it does *not*, and the scope of
the claim.

## Headline result (month 2025-06, held-out temporal test set)

On the 2025-06 test period (763,287 trades / 1,774 markets; train 1,781,009 /
2,867 markets; global-timestamp split, no shuffle), overall test accuracy ±
market-clustered SE (block bootstrap over `condition_id`, 1,000 resamples):

| Direction source | Test accuracy | Clustered SE |
|---|---|---|
| corrected tick rule (baseline) | 0.6536 | ± 0.0043 |
| **GBT (LightGBM)** | **0.8175** | ± 0.0040 |
| CNN (1D, sequence) | 0.7941 | ± 0.0040 |

Both ML models beat the corrected tick rule by **~14–16 points** (GBT +16.4,
CNN +14.1; roughly 35 / 24 clustered SEs). The lift holds at **every price
decile** — the ML models do not buy their edge in one price region. See
`outputs/phase3/accuracy_by_decile.csv`: across deciles 0–9 the GBT ranges
0.75–0.86 while the corrected tick rule sits at 0.63–0.70, and the GBT exceeds the
baseline in all ten. The headline model is the **GBT**; the sequence model
underperforming it is itself a reported finding (see below).

Source: `outputs/phase3/metrics.json`, `outputs/phase3/accuracy_by_decile.csv`.

## Leakage cleared: the result is not a maker-identity proxy

A natural worry is that maker identity (who provided liquidity) acts as a label
proxy — that the GBT secretly learns "maker X ⇒ direction Y" rather than reading
the tape. The ablation (`outputs/phase3/ablation_leakage_check.json`, figure
`outputs/phase3/figures/ablation_accuracy.png`) rules this out:

- **Maker features alone are random.** Using only `maker_cum_share` +
  `maker_is_top` gives **0.5052 ± 0.0026** — indistinguishable from a coin flip.
- **Dropping maker features does not move the result.** Full 0.8175 →
  drop-maker 0.8179 (Δ **+0.0004**, within noise).

So maker identity carries essentially no directional signal, and the GBT's
accuracy does not depend on it. The headline result is **not** a maker-identity
leak.

## The true mechanism: recent price-change magnitude and short-window trajectory

The signal lives in the **rolling price-change features** — the magnitude and
recent trajectory of price moves, not in any hand-built sequence/run structure.
From the full-model gain importances
(`outputs/phase3/figures/feature_importance.png`,
`ablation_leakage_check.json → full_model_top15_gain_importance`), the top
features are `roll_dp_3`, `roll_dp_5`, `dp_event`, `p_event`, `roll_dp_10` — the
short-window sums of signed price change plus the current change and price level.
These dominate every other family (size, timing, maker, category).

Two ablations confirm that the *explicit* sequence machinery is **not**
load-bearing:

- **Run-structure features are not load-bearing.** Dropping `zero_tick_run`,
  `signed_dp_run`, and `trades_since_price_change` gives 0.8175 → **0.8178**
  (Δ **+0.0003**). The model does not need the engineered run counters.
- **Deep sequence modeling does not help.** The 1D-CNN over a 32-trade trailing
  window (0.7941) **underperforms** the non-sequential GBT (0.8175) by ~2.3 pts
  (~6 SEs). A model with explicit access to the trade sequence loses to a tree
  that sees only the current row's rolling-window aggregates.

Together: the edge comes from *how much* price recently moved and *which way*
over a short window — a few rolling aggregates — not from modeling the trade
sequence as a sequence.

## Honest framing for the paper

The defensible claim is about **information**, not architecture:

> The classical single-tick rule infers direction from only the **sign of the
> most recent price change**. A model that additionally uses the **magnitude of
> the recent price change and the short-window price trajectory** (e.g.
> `roll_dp_3/5/10`, `dp_event`) recovers taker direction far more accurately —
> ~16 points over the price-bin-corrected tick rule on the 2025-06 test set,
> flat across all price deciles.

Do **not** frame this as "the model exploits sequence structure / serial
autocorrelation." The evidence is against that framing: explicit run-structure
features add nothing and the sequence CNN loses to the tree. Lead with the GBT as
the headline model and **report the CNN underperformance as a finding** — deeper
sequence modeling is not what drives the lift; a handful of recent-price-change
aggregates is.

## Scope caveat

The absolute **0.82 is month-specific** and should not be quoted as a general
accuracy. 2025-06 is a single liquid month — the corrected tick rule collapses to
the raw tick rule here (the flip map fired on 0 bins:
`metrics.json → corrected_tr_flip_bins = []`), the liquid-month selection-artifact
regime that Qin & Yang (arXiv:2606.04217) debunk.

The defensible claims are therefore **relative**:

1. the **+16-point lift** of the GBT over the corrected tick rule, and
2. **decile-flatness** — the lift holds across all price levels.

We make **no full-panel absolute-accuracy claim**. Reproducing the ~202M-trade
Standard-Binary panel is out of scope at the single-month (5 GB) working scale;
the full-panel near-random behavior of classical rules is **cited from Qin & Yang,
not reproduced here**. The paper should state this scope explicitly.

## Provenance

- `outputs/phase3/metrics.json` — overall accuracies, split, clustered-SE method.
- `outputs/phase3/accuracy_by_decile.csv` — per-decile accuracy (decile-flatness).
- `outputs/phase3/ablation_leakage_check.json` — four-subset ablation + top-15 gain.
- `outputs/phase3/figures/ablation_accuracy.png` — ablation bar chart.
- `outputs/phase3/figures/feature_importance.png` — top-15 gain importances.
