# Leakage Audit — Phase 2 Causal Feature Pipeline

Every feature emitted by `src/features/build.py::build_features` is listed below
with its exact inputs, its window, and a one-line justification that it uses no
**current-trade direction** and no **future information**.

## Ground rule: what is and is not a label

The ground-truth aggressor direction — `taker_direction` (string `BUY`/`SELL`)
and its signed form `D ∈ {+1,−1}` (see `src/data/normalize.py`) — is the **label**
the classifier predicts. It is NEVER an input to any feature. `D` is carried
through the feature frame untouched, only so training/eval can read it as `y`.

By contrast, the current trade's **price, size, timing, and maker/taker identity**
are observable on the tape the instant the fill is recorded. They do not reveal
the aggressor's signed direction (a 0.55→0.55 zero-tick is consistent with either
a BUY or a SELL; a large trade can be either). Using the *current* trade's price,
size, and timing is therefore fair game and keeps the comparison to the tick rule
apples-to-apples — the tick rule itself reads the current trade's `p_event`.

`p_event` (and its alias `price_level`) is a **price transform**, not a direction:
`p_event = price` or `1 − price` depending on `outcome_seq`, with no reference to
`taker_direction`. It is the same quantity the tick rule and BVC consume.

All per-series stats are computed in the **locked within-market order**
`(condition_id, asset_id, block_timestamp, seq)` from `src/data/load.py` — never
re-sorted by price or by the label. Trailing-window (`rolling_*`) ops read the
current row and the N−1 rows before it and cannot see later rows; the
maker-share is expanding and strictly-before.

## Feature table

| Feature | Exact inputs | Window | No-leakage justification |
|---|---|---|---|
| `p_event` | `p_event` | current | Price transform of the current observable price; not direction. Tick rule reads the same. |
| `price_level` | `p_event` | current | Alias of `p_event`; exposes the level because the direction-bias gradient is price-dependent. Observable, not direction. |
| `dp_event` | `p_event` (cur − prev in series) | trailing 2 (cur+prev) | Difference vs the **previous** trade's price only; never reads a future price or any direction. Null on first-in-series. |
| `roll_dp_3` | `dp_event` | trailing 3 | Sum of Δp over current + 2 prior trades; strictly backward. |
| `roll_dp_5` | `dp_event` | trailing 5 | Sum of Δp over current + 4 prior; strictly backward. |
| `roll_dp_10` | `dp_event` | trailing 10 | Sum of Δp over current + 9 prior; strictly backward. |
| `zero_tick_run` ⚠ | `p_event` (Δp == 0 run) | **current-inclusive** | Counts consecutive same-**price** trades up to & incl. current. Uses the current trade's *price* (observable), never its direction. See ⚠ note. |
| `signed_dp_run` ⚠ | `p_event` (sign of Δp run) | **current-inclusive** | Counts consecutive trades sharing the current Δp **sign**. The sign is of a price change between two observed prices, not of the aggressor's direction. See ⚠ note. |
| `trades_since_price_change` ⚠ | `p_event` (change indicator) | **current-inclusive** | Trades since the last strict price change, incl. current. Built only from observed prices. See ⚠ note. |
| `usdc_amount` | `usdc_amount` | current | Current trade's notional size; observable, direction-agnostic. |
| `log_usdc_amount` | `usdc_amount` | current | `log1p` of current size; monotone transform of an observable. |
| `roll_mean_size_5` | `usdc_amount` | trailing 5 | Mean size over current + 4 prior trades; strictly backward. |
| `roll_max_size_5` | `usdc_amount` | trailing 5 | Max size over current + 4 prior trades; strictly backward. |
| `size_rank_20` ⚠ | `usdc_amount` | **trailing 20, current-inclusive** | Fraction of the trailing-20 window (incl. current) whose size ≤ current — "is this an unusually large trade". Reads current + 19 prior sizes only; no future, no direction. |
| `dt_seconds` | `block_timestamp` (cur − prev) | trailing 2 (cur+prev) | Seconds since the **previous** trade; never a future timestamp or any direction. Null on first-in-series. |
| `roll_mean_dt_5` | `dt_seconds` | trailing 5 | Mean inter-trade time over current + 4 prior; strictly backward. |
| `maker_cum_share` | `usdc_amount`, `maker` | **expanding within series, strictly-before** | This maker's cumulative volume ÷ total cumulative volume **within the (condition_id, asset_id) series**, both over trades **strictly before** the current one (cum_sum shifted by 1). Per-series (not global) so it carries no cross-market lookahead. The current trade never enters its own share. 0/0 → 0.0. |
| `maker_is_top` | `maker_cum_share` | expanding, strictly-before | Threshold (`cfg.maker_top_share_threshold`) on the strictly-before share above; inherits its causality. |
| `neg_risk_flag` | `neg_risk` | current | Static market attribute (constant `false` post-filter; kept for completeness). Not direction. |
| `category` | `category` | current | Static market attribute; not direction. |
| `trade_idx_in_series` | row position in series | current | 0-based position in the locked order; counts only this row and earlier (it *is* the count of priors). No future, no direction. |
| `trades_so_far_in_series` | row position in series | current-inclusive | `trade_idx_in_series + 1` = trades seen up to & incl. current. No future, no direction. |

⚠ = borderline / current-inclusive — argued below.

## Why the current-inclusive features are safe

The run-structure features (`zero_tick_run`, `signed_dp_run`,
`trades_since_price_change`) and `size_rank_20` all include the **current trade**.
This is safe because:

- They read the current trade's **price** or **size** — quantities observable the
  moment the fill is recorded — and **never** its `taker_direction`/`D`.
- A zero-tick (Δp = 0) or a price up/down move is computed from two **observed
  prices**; it is not the aggressor's signed direction. A SELL into thin liquidity
  and a BUY at the same level can both produce a zero-tick, so the run length
  carries no label information about the *current* trade.
- The "run so far" and "size rank in the trailing window" are exactly the kind of
  state a real-time observer has at decision time — they look backward and at the
  present, never forward.

The distinction the audit enforces: **current price / size / timing = fair game;
current direction = forbidden.** Including the current trade's price in a run
length is fine; including the current trade's BUY/SELL is not.

## Lagged true direction is deliberately excluded

We do **not** feed lagged ground-truth direction (e.g. the previous trade's true
`D`) into any feature, even though it is technically past-only and non-leaking.
The reason is comparability, not causality: the tick rule, BVC, and the corrected
rule all infer direction from the price/size/timing tape alone. To claim the ML
classifier *beats* those rules on the same footing, it must also predict from the
tape alone. Granting the model lagged true labels would make the comparison
apples-to-oranges. This exclusion is a design choice recorded here; if a future
phase revisits it, it must be re-justified in this document first.

## No undocumented columns

`build_features` selects exactly `FEATURE_COLUMNS` (the 22 features above) plus
the key `(condition_id, asset_id, seq)` and the label `D`. The leakage test
`tests/test_features_causal.py` asserts the emitted feature set equals
`FEATURE_COLUMNS`, so any new column without a row in this table fails CI.
