# CLAUDE.md — Prediction-Market Trade-Direction Classifier

An ML research repo that learns Polymarket taker trade-direction (BUY/SELL on a normalized event-probability axis) from the on-chain trade tape, validated against 100% ground-truth labels from the Polymarket-v1 Database (Qin & Yang, arXiv:2606.04217). Goal: an arXiv-ready paper showing an ML classifier beats classical rules (tick rule, BVC, and a price-bin-corrected tick rule), stays flat across price levels, and de-biases downstream VPIN/OFI. Solo author: Sukhman Balagan.

## Stack & Commands
**Stack:** Python 3.12 · uv (env + deps) · polars (parquet at scale) · pandas/pyarrow · scikit-learn · XGBoost/LightGBM · PyTorch (sequence model) · huggingface_hub + datasets (data access) · matplotlib · ruff · pytest

Development
- `uv venv && source .venv/bin/activate` — create/activate the environment (do this before running anything)
- `uv pip install -e .` — install the package and deps from pyproject
- `python -m src.data.download --month YYYY-MM` — pull one monthly parquet partition from HF (ASK FIRST — network + disk)
- `python -m src.<module>` — run a pipeline stage

Testing & Quality
- `pytest` — run the test suite (synthetic-data unit tests)
- `pytest tests/test_leakage.py` — the causal-feature leakage guard (must pass before any model trains)
- `ruff check . && ruff format .` — lint and format

Other
- `python -m src.baselines.reproduce` — reproduce tick rule + BVC + corrected baseline on a loaded month

## Architecture
- `src/data/` — HF download, parquet loading, schema parsing
- `src/data/filters.py` — relayer exclusion, neg_risk + Up-Down restriction, Standard Binary selection
- `src/data/normalize.py` — signed-direction normalization (the outcome_seq=2 sign flip → D ∈ {+1,−1})
- `src/baselines/` — tick rule, BVC, and the price-bin-corrected tick rule
- `src/features/` — causal trailing-window tape features + the leakage audit
- `src/models/` — GBT and sequence model + training loop
- `src/eval/` — by-price-decile, by-category, clustered evaluation, calibration (reliability/ECE)
- `src/downstream/` — VPIN + OFI recompute under each direction source
- `data/` — downloaded parquet partitions (gitignored, large)
- `outputs/` — figures, tables, metrics JSON (every paper number traces to a file here)
- `paper/` — LaTeX scaffold
- `tests/` — synthetic-data unit tests, leakage guard

## Behavioral Guidelines
Rules that reduce common LLM coding mistakes. They bias toward caution over speed; on trivial tasks, use judgment.

### 1. Think Before Coding
Don't assume. Don't hide confusion. Surface tradeoffs.
- State assumptions explicitly; if uncertain, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- The single highest-risk area is feature leakage: if it's unclear whether a feature is causal, stop and ask before building it.

### 2. Simplicity First
Minimum code that solves the problem. Nothing speculative.
- No features beyond what the current phase asks for.
- No abstractions for single-use code; no config knobs nobody requested.
- Develop on a sampled / single-month subset; do not write full-1.2B-row machinery until final numbers are needed.
- If 200 lines could be 50, rewrite it.

### 3. Surgical Changes
Touch only what you must. Clean up only your own mess.
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor what isn't broken. Match existing style.
- Notice unrelated dead code? Mention it — don't delete it.
- Remove only imports/vars your change orphaned.

### 4. Goal-Driven Execution
Define success criteria. Loop until verified.
- Each phase has an explicit gate; treat it as the definition of done.
- "Reproduce the baseline" → match the paper's 49.83% (TR) / 50.51% (BVC) on the full unselected panel and the per-price-bin gradient, then stop.
- "Add a feature" → add its line to the leakage audit and a synthetic test before using it.
- Before marking done, run `pytest && ruff check .` and confirm green.

## Project Rules
- **Ground truth is never a feature.** NEVER feed the current trade's `taker_direction` (or any future trade's) into a model. Lagged *true* direction is off-limits unless explicitly justified in the leakage audit; prefer modeling from the price/size/timing tape so the comparison to the tick rule is apples-to-apples.
- **Evaluate on the full unselected panel.** NEVER report accuracy from a cherry-picked liquid month (the paper debunks a 69.3% March-2024 figure as a selection artifact). The classification universe is the ~202M Standard Binary trades.
- **Match the paper's filters exactly** for comparability: exclude the two relayer/router addresses, exclude neg_risk and Up-Down markets, drop unmatched metadata, require ≥30 trades per market. Document any deviation.
- **Temporal splits only.** NEVER random-shuffle train/test — train on earlier months, test on later. Report the split.
- **Clustered evaluation.** Trades within a market are not independent; report blocked/clustered metrics, not naive per-trade IID stats.
- **Reproduce the data layer, don't reinvent it.** Use the dataset's `daily_aligned`/`ctf` layers for clean analysis; `orderfilled` is the raw nominal tape. Dataset license is CC-BY-4.0 — attribute Qin & Yang.
- **Python hygiene:** activate the venv before running anything; type hints on signatures; no bare `except:`; never call sync funcs in an async context.
- **Git push format:**
git add . && git commit -m "short relevant summary of what was done" && git push origin staging
Branch is `main` unless specified otherwise.

## META — Maintaining This Document
When adding a rule:
1. Start with NEVER or ALWAYS — not "try to" or "prefer".
2. Only add it after a real violation caused a real problem.
3. Be concrete — include the actual command, path, or snippet.
4. Update any quick-reference list at the top when you add below.
5. Keep the file tight — delete stale rules rather than letting it sprawl.