# Learning Polymarket Taker Trade Direction from the On-Chain Tape

An ML classifier infers Polymarket **taker trade direction** (BUY/SELL on a
normalized event-probability axis) from the on-chain trade tape alone. On a
representative liquid month it beats a price-bin-corrected tick rule by about
**16 percentage points**, stays flat across price deciles where the classical
rule is price-dependent, and—when its predicted directions are substituted into
standard microstructure measures—recovers ground-truth **VPIN and OFI** markedly
better than the classical rule. All accuracy is validated against the 100%
ground-truth taker-direction labels in the Polymarket-v1 Database.

## Key results

Test accuracy on the held-out 2025-06 period (763,287 trades / 1,774 markets),
± market-clustered standard error (block bootstrap over `condition_id`):

| Direction source                | Test accuracy | Clustered SE |
|---------------------------------|---------------|--------------|
| Corrected tick rule (baseline)  | 0.6536        | ± 0.0043     |
| GBT (LightGBM)                  | **0.8175**    | ± 0.0040     |
| CNN (1D sequence)               | 0.7941        | ± 0.0040     |

- **Leakage ablation.** The result is not a maker-identity proxy: maker features
  *alone* give 0.5052 (chance), and dropping the maker features leaves the full
  model essentially unchanged (0.8175 → 0.8179). The signal lives in the recent
  magnitude and short-window trajectory of price changes.
- **Downstream.** Substituting predicted directions raises the market-level
  Pearson correlation with ground-truth OFI from 0.27 (corrected tick rule) to
  0.68 (GBT), and recovers VPIN better than the classical rule as well.

## Scope (read before quoting numbers)

Results are from a **single liquid month (June 2025)**. The claims are
deliberately **relative**: the ~16-point lift over the corrected tick rule and
its flatness across price deciles. The absolute ~0.82 is month-specific and is
**not** a general accuracy figure. The full-panel near-random behavior of
classical rules is **cited from Qin & Yang**, not reproduced here.

## Data

Polymarket-v1 Database: https://huggingface.co/datasets/TimeSeventeen/Polymarket-v1
(license **CC-BY-4.0**; attribute Qin & Yang). Analysis uses the dataset's
cleaned **`daily_aligned`** layer rather than the raw nominal `orderfilled` tape.

Access requires a Hugging Face read token:

```bash
huggingface-cli login   # paste a read token
```

## Setup & reproduce

```bash
# environment
uv venv && source .venv/bin/activate
uv pip install -e .

# checks (the leakage guard must pass before any model trains)
pytest && ruff check .

# pull one monthly partition (network + disk)
python -m src.data.download --month 2025-06

# classical baselines: tick rule + BVC + price-bin-corrected tick rule
python -m src.baselines.reproduce

# train + evaluate the classifiers (load, filter, normalize, build causal
# features, fit the GBT and CNN, clustered + by-decile evaluation) — Phase 3
python -m src.eval.run_phase3

# downstream VPIN / OFI recovery under each direction source — Phase 4
python -m src.downstream.run_phase4

# calibration (reliability, ECE, Brier) — Phase 5
python -m src.eval.calibration
```

Every number the paper reports traces to a file under `outputs/`; the result
artifacts (`.json`, `.csv`, and figure `.png`) are tracked in this repo.

## Repo layout

```
src/
  data/         HF download, parquet loading, filters, signed-direction normalize
  baselines/    tick rule, BVC, price-bin-corrected tick rule
  features/     causal trailing-window tape features + leakage audit
  models/       GBT and 1D-CNN sequence model + training loop
  eval/         clustered / by-decile / by-category evaluation, calibration, plots
  downstream/   VPIN + OFI recompute under each direction source
outputs/        metrics JSON, CSV tables, and figures (the paper's sources)
paper/          dual-format LaTeX (arXiv article + ACM sigconf)
tests/          synthetic-data unit tests, leakage and ordering guards
```

## Paper

The `paper/` directory builds both formats from a single shared body:

```bash
cd paper && make all   # -> main_arxiv.pdf and main_acm.pdf
```

## Citation

Preprint placeholder (update once the arXiv ID is assigned):

```bibtex
@misc{balagan2026polymarket,
  title  = {Learning Polymarket Taker Trade Direction from the On-Chain Tape},
  author = {Balagan, Sukhman},
  year   = {2026},
  note   = {Preprint}
}
```
