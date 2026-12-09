# Guide for coding agents

Replicates Valeyre, Grebenkov, Aboura, "Diffusion of the correlation matrix of stock returns: empirical patterns and a model driven by the volatility of risk factors" (arXiv:2612.04096v2): measurement of the diffusion of the reduced correlation matrix from five-minute returns (exp1, exp2) and six calibrated diffusion models compared on 21 criteria (exp3–exp9).

## Layout
- `src/`: flat modules (estimation, factors, increments, variogram, models, evaluation, comparison); all parameters in `src/config.py`.
- `data/data_loader.py`: the only market-data loader (QuantX Dataloader for bars, Massive REST for reference data); cache in `data/cache/`.
- `exp/`: one script per experiment, run as `python -m exp.<name>`; exp1 first (builds measured matrices in `/tmp/qca_results`).
- `tests/`: pytest; `market_data` tests are skipped without API keys.
- `results/`: aggregate tables, static PNG plots and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; keys in an uncommitted `.env` (see `.env.example`).
- Tests: `python -m pytest -m "not market_data"` (all: `python -m pytest`).
- Experiments / paper configuration: `bash reproduce.sh` (defaults are the paper configuration).

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; API keys only in `.env`.
- No downloaded data, caches or date-indexed series in the repository; results hold aggregate tables and PNG/PDF only.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
