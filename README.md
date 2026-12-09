# Diffusion of the correlation matrix of stock returns

Replication of: Sébastien Valeyre, Denis S. Grebenkov, Sofiane Aboura, *Diffusion of the correlation matrix of stock returns: empirical patterns and a model driven by the volatility of risk factors*, arXiv:2612.04096v2.

The repository measures how the reduced 23×23 correlation matrix C_p(t) of the 500 most liquid US stocks (five-minute returns, 2013–2018, 23 market-neutral factors) diffuses, and compares six diffusion models — stochastic-FCL (the paper's model), Wishart, mean-reverting Wright–Fisher, and three walks on rotation matrices (Gram–Schmidt, Kac with drift, SDE) — each calibrated on one parameter to the same target (7.57).

| Experiment | Script | Content |
|---|---|---|
| 1 | `exp/exp1_patterns.py` | Estimation of C_p(t) (Appendix B), increments S⁰, S¹, S², \|λ\|max(τ), N_eff, Ω_0, C_p0 |
| 2 | `exp/exp2_variogram.py` | Normalised variogram of the factor correlation levels (Figure 1) |
| 3 | `exp/exp3_stochastic_fcl.py` | Stochastic-FCL model |
| 4 | `exp/exp4_wishart.py` | Wishart process |
| 5 | `exp/exp5_wright_fisher.py` | Wright–Fisher diffusion, Table 5 |
| 6 | `exp/exp6_gram_schmidt.py` | Gram–Schmidt walk |
| 7 | `exp/exp7_kac_walk.py` | Kac walk with drift |
| 8 | `exp/exp8_sde_rotations.py` | SDE on rotation matrices |
| 9 | `exp/exp9_comparison.py` | Table 4 / Figure 6: criteria and mean ranks |

Findings, deviations and items not reproduced: `results/RESULTS.md`.

## Setup

```
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

Five-minute bars come from the QuantX Dataloader; reference data, fundamentals and daily series from Massive REST (`data/data_loader.py`). Downloaded data is cached in `data/cache/` and series-level intermediate arrays in `/tmp/qca_results`, outside version control. Experiment 1 must run first: it builds the measured daily matrices used by experiments 2–9.

## Usage

From the repository root:

```
python -m pytest -m "not market_data"     # unit tests
python -m pytest                          # also the market-data tests (need API keys)
python -m exp.exp1_patterns
python -m exp.exp2_variogram
python -m exp.exp3_stochastic_fcl         # likewise exp4 ... exp8
python -m exp.exp9_comparison
bash reproduce.sh                         # tests and all experiments
```

All parameters are in `src/config.py` and follow the paper (2000 paths, 4000-day FCL series, lags 1..50, K = 23); the paper configuration is the default.
