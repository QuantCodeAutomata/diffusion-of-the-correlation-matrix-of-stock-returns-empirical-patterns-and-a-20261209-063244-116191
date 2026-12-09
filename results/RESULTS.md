# Results

Paper: Sébastien Valeyre, "Diffusion of the correlation matrix of stock returns: empirical patterns and a model driven by the volatility of risk factors", arXiv:2612.04096v2 [q-fin.PM], December 2026.

Verdicts follow one rule: *reproduced* if the replication is within 10% of the paper's value with the same sign; *not reproduced* if the sign differs or the difference exceeds 50%; otherwise *partially reproduced*. All numbers come from the files in `results/` written by the final run (`python -m exp.<name>`); the comparison tables below were assembled from those files.

Two benchmark configurations are used by the model experiments (exp3–exp9): **paper benchmarks** (Ω_0 of Table 2 and calibration target 7.57 as published, measured eigenvalue samples from exp1) and **measured benchmarks** (Ω_0 and target recomputed from the replication's own measured matrices, 8.59). Paper-configuration tables are the ones compared with the paper below.

## Experiment 1 — Empirical diffusion patterns of the reduced correlation matrix (2013–2018)

Setup: 500 most liquid US stocks (as of 2013-01-02), five-minute log returns, three-stage EMA estimation (period 5 days, Eqs. 12–16), K = 23 market-neutral factors, C_p(t) of Eq. 1, increments S⁰, S¹, S² of Eqs. 2–4 for τ = 1..50. Files: `exp1_summary.csv`, `exp1_lmax_by_lag.csv`, `exp1_neff_by_lag.csv`, `exp1_omega0.csv`, `exp1_Cp0.csv`, `exp1_lmax_curves.png`, `exp1_eigenvalue_distributions.png`. Realised sample: 1480 trading days (2013-02-14 to 2018-12-31, after a 30-day burn-in of the EMAs), 498 stocks.

### exp1 table

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| Calibration target (mean over tau of λmax S0) | 8.59 | 7.57 | +13% | partially reproduced |
| λmax S0 tau=10 | 5.83 | 5.5 | +6% | reproduced |
| λmax S0 tau=20 | 8.4 | 7.7 | +9% | reproduced |
| λmax S0 tau=30 | 10.1 | 8.9 | +14% | partially reproduced |
| λmax S0 tau=40 | 11.2 | 9.7 | +16% | partially reproduced |
| λmax S0 tau=50 | 11.9 | 10.1 | +18% | partially reproduced |
| λmax S1 tau=10 | 4.79 | 4 | +20% | partially reproduced |
| λmax S1 tau=20 | 7.02 | 5.8 | +21% | partially reproduced |
| λmax S1 tau=30 | 8.49 | 6.8 | +25% | partially reproduced |
| λmax S1 tau=40 | 9.4 | 7.6 | +24% | partially reproduced |
| λmax S1 tau=50 | 9.97 | 8.1 | +23% | partially reproduced |
| λmax S2 tau=10 | 0.937 | 0.86 | +9% | reproduced |
| λmax S2 tau=20 | 1.39 | 1.18 | +18% | partially reproduced |
| λmax S2 tau=30 | 1.67 | 1.36 | +23% | partially reproduced |
| λmax S2 tau=40 | 1.87 | 1.49 | +25% | partially reproduced |
| λmax S2 tau=50 | 2.03 | 1.6 | +27% | partially reproduced |
| N_eff S0 tau=1 | 5.8 | 8.2 | -29% | partially reproduced |
| N_eff S0 tau=10 | 6.52 | 7.6 | -14% | partially reproduced |
| N_eff S0 tau=30 | 6.4 | 7.1 | -10% | reproduced |
| N_eff S1 tau=1 | 6.35 | 9.2 | -31% | partially reproduced |
| N_eff S1 tau=10 | 7.19 | 8.9 | -19% | partially reproduced |
| N_eff S1 tau=30 | 7.13 | 8.1 | -12% | partially reproduced |
| N_eff S2 tau=1 | 11 | 14 | -21% | partially reproduced |
| N_eff S2 tau=10 | 12.4 | 14 | -11% | partially reproduced |
| N_eff S2 tau=30 | 11.9 | 13.2 | -10% | reproduced |
| Ω_0 rank 1 | 20.4 | 22.7 | -10% | partially reproduced |
| Ω_0 rank 2 | 11.8 | 12.6 | -6% | reproduced |
| Ω_0 rank 5 | 4.31 | 5.36 | -20% | partially reproduced |
| Ω_0 rank 10 | 1.87 | 2.16 | -13% | partially reproduced |
| Ω_0 rank 15 | 1.01 | 1.09 | -7% | reproduced |
| Ω_0 rank 20 | 0.696 | 0.75 | -7% | reproduced |
| Ω_0 rank 23 | 0.418 | 0.6 | -30% | partially reproduced |

Calibration target (the 7.57 benchmark): the replication measures 8.59 (+13%), *partially reproduced*. The qualitative patterns hold: |λ|max(τ) grows with τ and saturates, S⁰ > S¹ > S² at every lag, N_eff of S⁰ is about one third of K (5.8–6.5 against 8.2–7.1) and well below the Gaussian value 16.6. Eigenvalue distributions (`exp1_eigenvalue_distributions.png`) are peaked at zero with long tails. The measured Ω_0 is lower than Table 2 in the leading and trailing ranks (see the table and `exp1_omega0.csv`) and the increments are larger and more concentrated than the paper's. The cause was not identified: the factor weights ω_ai(t) are built here from stock characteristics (see Deviations), which is the most direct candidate, but no run isolated it.

## Experiment 2 — Normalised variogram of the factor correlation levels

Files: `exp2_variogram_summary.csv` (per factor), `exp2_aggregate.csv`, `exp2_guide_line.csv`, `exp2_variograms.png`. Variograms of Eq. 10 (τ_0 = 5 days, lags up to 160) of the 23 daily FCL series (raw and log-normalised series both computed), against the Eq. 11 guide line with 1/α = 60 days.

| Metric | Replication | Paper | Verdict |
|---|---|---|---|
| Factors whose variogram exceeds 1 between 5 and ~20 days (raw FCL) | 100% | all (qualitative) | reproduced |
| Mean lag of the variogram maximum, raw FCL | 24.0 days | 5–~20 days | partially reproduced |
| Factors below the 2×OU(60 d) guide line at τ = 60 (raw FCL) | 61% | most factors | reproduced |
| Factors below the guide line at τ = 160 (raw FCL) | 74% | most factors | reproduced |
| Guide line 2×V(τ), 1/α = 60 d, τ = 20…160 | 1.77, 1.52, 1.32, 1.15, 1.01, 0.90, 0.81, 0.73 | 1.75, 1.50, 1.30, 1.15, 1.00, 0.90, 0.80, 0.70 | reproduced |
| Guide line at τ = 0 | 2.08 | 2.00 | reproduced (+4%) |

Qualitatively the paper's reading holds: the variograms rise above 1 (signature of the moving averages) and then decrease, mostly faster than a 60-day relaxation time. The variogram is computed on the raw daily FCL (Appendix A, "here the daily FCL") and, for comparison, on the log series.

## Experiment 3 — Stochastic-FCL model

Files: `exp3_stochastic_fcl_summary.csv`, `exp3_stochastic_fcl_lmax_curves.csv`, `exp3_stochastic_fcl_curves.png`, `exp3_stochastic_fcl_distributions.png`. One 4000-day series of C_p^sim(t) = D^(1/2) C_p0 D^(1/2) with C_p0 the time average of the measured C_p(t), Euler recursion of Eq. 17 (α = 1/60), σ calibrated by root finding on the target.

Calibrated parameters (all models):

| Model | Parameter | Calibrated on target 7.57 | Calibrated on measured target | Paper |
|---|---|---|---|---|
| stochastic_fcl | sigma | 0.09773 | 0.106 | 0.0877 |
| wishart | sigma | 0.06661 | 0.1491 | 0.0656 |
| wright_fisher | u (process time per day) | 0.001258 | 0.008699 | 0.00119 |
| gram_schmidt | epsilon | 0.01984 | 0.02571 | 0.0198 |
| kac_walk | theta | 0.1094 | 0.1427 | 0.109 |
| sde_rotations | epsilon | 0.02613 | 0.0332 | 0.0257 |

Stochastic-FCL, paper benchmarks, against the paper's Section 4–5 values:

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 10.1 | 10.7 | -6% | reproduced |
| λmax S1 tau=50 | 8.2 | 8.35 | -2% | reproduced |
| λmax S2 tau=50 | 1.36 | 1.39 | -2% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 8.03 | 8.3 | -3% | reproduced |
| N_eff S1 (mean over tau=1,10,30) | 8.75 | 9 | -3% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 13.5 | 13.6 | -1% | reproduced |

Calibrated σ: 0.0977 against 0.0877 (+11%) with the paper target 7.57, *partially reproduced*; 0.106 when calibrated to the replication's own target 8.59. Errors on |λ|max and KS distances against the measured samples are in `exp3_stochastic_fcl_summary.csv` and are compared with the paper in Experiment 9. The mechanism is observed: with a non-diagonal C_p0 the model reproduces the long tails and the N_eff of the data.

## Experiment 4 — Wishart-process model

Files: `exp4_wishart_*`. 2000 paths, L = 30, B_t(τ) built as one Brownian path per t with independent N(0, 1) daily increments, so that the entries at lag τ are N(0, τ).

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 9.37 | 9.4 | -0% | reproduced |
| λmax S1 tau=50 | 7.89 | 7.9 | -0% | reproduced |
| λmax S2 tau=50 | 1.74 | 1.72 | +1% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 9.78 | 9.8 | -0% | reproduced |
| N_eff S1 (mean over tau=1,10,30) | 11.2 | 11.1 | +1% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 16 | 16 | +0% | reproduced |

σ = 0.0666 against 0.0656 (+2%): reproduced.

## Experiment 5 — Mean-reverting Wright–Fisher diffusion

Files: `exp5_wright_fisher_*`, `exp5_table5.csv`. Table 5 equilibrium trade-off (long-run simulation of the process, with the semicircle KS distance), then the dynamics with r = 1, (k, a) = (8.51, 0.9), four corrected-Euler steps per day, 2000 paths, calibration of the process time u per day.

Table 5 (all six values of r; correlation s.d., maximal pooled S² eigenvalue, skewness, KS distance to the semicircle, |λ|max of S⁰; the paper's minimum S² eigenvalue is not compared):

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| r=1 corr s.d. | 0.21 | 0.21 | -0% | reproduced |
| r=1 S2 eig max (pooled) | 3.59 | 3.38 | +6% | reproduced |
| r=1 skewness | 0.935 | 0.94 | -0% | reproduced |
| r=1 KS to semicircle | 0.191 | 0.192 | -1% | reproduced |
| r=1 λmax S0 | 10.1 | 10.1 | +0% | reproduced |
| r=1.5 corr s.d. | 0.177 | 0.178 | -0% | reproduced |
| r=1.5 S2 eig max (pooled) | 2.84 | 2.69 | +5% | reproduced |
| r=1.5 skewness | 0.772 | 0.79 | -2% | reproduced |
| r=1.5 KS to semicircle | 0.142 | 0.142 | -0% | reproduced |
| r=1.5 λmax S0 | 8.39 | 8.4 | -0% | reproduced |
| r=3 corr s.d. | 0.127 | 0.127 | -0% | reproduced |
| r=3 S2 eig max (pooled) | 1.85 | 1.85 | -0% | reproduced |
| r=3 skewness | 0.549 | 0.56 | -2% | reproduced |
| r=3 KS to semicircle | 0.082 | 0.085 | -4% | reproduced |
| r=3 λmax S0 | 5.84 | 5.8 | +1% | reproduced |
| r=6 corr s.d. | 0.0898 | 0.09 | -0% | reproduced |
| r=6 S2 eig max (pooled) | 1.24 | 1.23 | +1% | reproduced |
| r=6 skewness | 0.389 | 0.4 | -3% | reproduced |
| r=6 KS to semicircle | 0.051 | 0.054 | -6% | reproduced |
| r=6 λmax S0 | 4.08 | 4.1 | -1% | reproduced |
| r=13 corr s.d. | 0.0612 | 0.061 | +0% | reproduced |
| r=13 S2 eig max (pooled) | 0.802 | 0.79 | +2% | reproduced |
| r=13 skewness | 0.264 | 0.27 | -2% | reproduced |
| r=13 KS to semicircle | 0.0313 | 0.033 | -5% | reproduced |
| r=13 λmax S0 | 2.75 | 2.8 | -2% | reproduced |
| r=30 corr s.d. | 0.0403 | 0.04 | +1% | reproduced |
| r=30 S2 eig max (pooled) | 0.505 | 0.5 | +1% | reproduced |
| r=30 skewness | 0.173 | 0.18 | -4% | reproduced |
| r=30 KS to semicircle | 0.0193 | 0.024 | -20% | partially reproduced |
| r=30 λmax S0 | 1.81 | 1.8 | +0% | reproduced |

Dynamics:

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 9.6 | 9.5 | +1% | reproduced |
| λmax S2 tau=50 | 2.21 | 2.2 | +1% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 10.8 | 10.8 | +0% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 16.4 | 16.5 | -0% | reproduced |

u = 0.001258 against 0.00119 (+6%): reproduced. S¹ is unbounded as in the paper (error on |λ|max of S¹ of order 10¹⁰ in `exp9_criteria_measured_benchmarks.csv`; the paper reports >9).

## Experiment 6 — Gram–Schmidt walk on rotation matrices

Files: `exp6_gram_schmidt_*`. μ = 0.01, row-wise classical Gram–Schmidt in fixed order, 2000 paths.

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 10 | 9.9 | +1% | reproduced |
| λmax S1 tau=50 | 10 | 10 | +0% | reproduced |
| λmax S2 tau=50 | 2.52 | 2.51 | +0% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 8.51 | 8.5 | +0% | reproduced |
| N_eff S1 (mean over tau=1,10,30) | 8.51 | 8.5 | +0% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 12.9 | 12.9 | -0% | reproduced |

ε = 0.01984 against 0.0198 (+0.2%): reproduced.

## Experiment 7 — Kac walk with drift

Files: `exp7_kac_walk_*`. 15 random rotations and 10 reversions per day, g = 0.2, 2000 paths.

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 9.35 | 10 | -6% | reproduced |
| λmax S1 tau=50 | 9.35 | 9.3 | +1% | reproduced |
| λmax S2 tau=50 | 2.48 | 2.49 | -0% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 7.91 | 8.5 | -7% | reproduced |
| N_eff S1 (mean over tau=1,10,30) | 7.91 | 8.5 | -7% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 11.8 | 12.8 | -8% | reproduced |

θ = 0.1094 against 0.109 (+0.4%): reproduced.

## Experiment 8 — SDE on rotation matrices

Files: `exp8_sde_rotations_*`. μ = 0.02 per day, five Euler steps per day with row-wise Gram–Schmidt re-orthonormalisation, 2000 paths.

| Metric | Replication | Paper | Rel. diff. | Verdict |
|---|---|---|---|---|
| λmax S0 tau=50 | 8.85 | 8.7 | +2% | reproduced |
| λmax S1 tau=50 | 8.85 | 8.7 | +2% | reproduced |
| λmax S2 tau=50 | 2.29 | 2.26 | +1% | reproduced |
| N_eff S0 (mean over tau=1,10,30) | 8.46 | 8.5 | -0% | reproduced |
| N_eff S1 (mean over tau=1,10,30) | 8.46 | 8.5 | -0% | reproduced |
| N_eff S2 (mean over tau=1,10,30) | 12.8 | 12.8 | -0% | reproduced |

ε = 0.02613 against 0.0257 (+1.7%): reproduced.

## Experiment 9 — Comparison of the six models (Table 4, Figure 6)

Files: `exp9_criteria_paper_benchmarks.csv`, `exp9_criteria_measured_benchmarks.csv`, `exp9_criteria_paper_reported.csv` (the paper's Table 4 / Figure 6 values), `exp9_mean_ranks.csv`, `exp9_heatmap_*.png`. 21 criteria (3 errors on |λ|max, 9 KS distances, 9 rescaled KS distances); models ranked 1–6 per criterion, average rank for ties.

Mean ranks:

| Model | Paper (reported) | Replication, Ω_0 and target 7.57 from the paper | Replication, Ω_0 and target re-measured |
|---|---|---|---|
| stochastic_fcl | 1.2 | 1.67 | 1.52 |
| gram_schmidt | 2.8 | 2.48 | 2.62 |
| sde_rotations | 3.1 | 3.00 | 2.76 |
| kac_walk | 4.1 | 3.52 | 3.48 |
| wishart | 4.5 | 5.00 | 4.95 |
| wright_fisher | 5.3 | 5.33 | 5.67 |

Mean-rank verdicts (paper-benchmark configuration): stochastic-FCL 1.67 vs 1.2 *partially reproduced*; Gram–Schmidt 2.48 vs 2.8 *partially reproduced*; SDE 3.00 vs 3.1 *reproduced*; Kac 3.52 vs 4.1 *partially reproduced*; Wishart 5.00 vs 4.5 *partially reproduced*; Wright–Fisher 5.33 vs 5.3 *reproduced*. Wright–Fisher is last and the stochastic-FCL model first in both configurations (measured-benchmark mean ranks: 1.52 and 5.67), which is the paper's headline conclusion (*reproduced*); the order of the middle models (Gram–Schmidt, SDE, Kac, Wishart) is Gram–Schmidt < SDE < Kac < Wishart in the paper-benchmark configuration, the paper's order being Gram–Schmidt < SDE < Kac < Wishart (*reproduced*).

Per-criterion verdicts of the individual 21 numbers (replication in `exp9_criteria_paper_benchmarks.csv` against the paper in `exp9_criteria_paper_reported.csv`), counted with the rule above:

| Model | Criteria reproduced | partially | not reproduced (of 21) |
|---|---|---|---|
| stochastic_fcl | 0 | 6 | 15 |
| wishart | 2 | 7 | 12 |
| wright_fisher | 4 | 7 | 10 |
| gram_schmidt | 2 | 5 | 14 |
| kac_walk | 2 | 10 | 9 |
| sde_rotations | 2 | 9 | 10 |

Most individual KS and |λ|max-error values are therefore not reproduced numerically: they depend on the measured eigenvalue samples and curves of Experiment 1, which differ from the authors' (larger |λ|max at long lags, lower N_eff). The same models run on the replication's own target (measured benchmarks) are in `exp9_criteria_measured_benchmarks.csv`. The ranking, which is relative, is more robust than the individual distances.

## Deviations from the paper

- **Data source.** The paper does not name its data vendor. Five-minute bars come from the QuantX Dataloader (market data from Massive), daily bars (characteristics, volatilities), fundamentals, SIC codes, the EUR/USD rate (`C:EURUSD`) and the ten-year Treasury yield from Massive REST. Prices are dividend-adjusted (Dataloader default). Five-minute returns are log returns on a regular-session slot grid; a missing bar carries the previous close (zero return); overnight changes are not used. The paper states 72 returns per day on average and the decay α_C/72 is used as in Eq. 12; the grid has 77 intraday returns per full session.
- **Universe.** The 500 stocks with the largest mean daily dollar volume (volume × VWAP) over the 20 trading days before 2013-01-02, among Massive common stocks listed on that date, delisted names included. The paper does not define "most liquid". Only 498 stocks are used: names with no bars at all after delisting are skipped (73 tickers have such post-delisting gaps, 223 empty ticker-years), and the intraday panel keeps 498 names with data. Any other failed request aborts the run.
- **Factor weights.** The maximum-variance weights (Eqs. 43 and 54 of the companion paper, ν = 1) are not reproduced in the paper. The 23 factor weights are built as ω_ai = z_ai/σ_i, with z_ai the winsorised, centred cross-sectional z-score of the characteristic of the stock the day before and σ_i the 60-day daily volatility; factor definitions (fundamental lags of 60 days, 250-day regression windows, momentum 252–21 days, 5-day reversal, 20-day turnover, SIC-range sectors) are interpretations listed in `src/config.py` and `src/factors.py`. The market mode is removed by centring. This is a substitute for the authors' weights.
- **Sample.** 2013-01-02 to 2018-12-31 with the first 30 days discarded as EMA burn-in (initialisation is not specified in the paper); the realised C_p series is 1480 days from 2013-02-14.
- **C_p0 and measured samples.** C_p0 is the time average of the replication's own C_p(t); the measured eigenvalue samples used by the KS criteria are the replication's own (the authors' are not published). Model experiments are therefore run in the paper-benchmark configuration (Ω_0 of Table 2, target 7.57) and in a measured-benchmark configuration (Ω_0 and target re-measured, 8.59).
- **Calibration.** The paper does not describe the calibration procedure: σ, u, ε and θ are found by bracketed root finding on the mean over τ = 1..50 of |λ|max(S⁰) with fixed seeds (SEED in `src/config.py`); equilibrium statistics of Table 5 come from a long-run simulation (`WF_EQ_*` in `src/config.py`).
- **Gap to the paper in Experiment 1.** The measured calibration target is 8.59 instead of 7.57, the leading unconditional eigenvalues are 5–30% below Table 2 and N_eff is 10–30% lower for τ = 1. The cause was not identified; it is attributed to no specific input because no run isolated it.
- **Model-comparison numbers.** Because the measured samples differ from the authors' (above), individual Table 4 numbers of the stochastic-FCL model are not reproduced (errors on |λ|max of 0.15/0.20/0.34 against 0.05/0.04/0.18). The cause of the difference is the Experiment 1 gap; the stochastic-FCL parameter itself (σ) is calibrated on 7.57 and is 11% above the paper's.
- **Wishart and rotation walks.** The Brownian matrix of the Wishart model is one daily-increment path per t across all lags (the paper does not specify the discretisation). Gram–Schmidt is the classical row-wise version without pivoting; the Kac reversion angle is the angle that maximises O_ii + O_jj on the (i, j) plane, with sequential re-selection of (i, j); the SDE antisymmetric increment has unit-variance upper-triangular entries scaled by √dt. The paper does not specify these details.

## Not reproduced

- The authors' exact maximum-variance factor weights and their measured daily matrices h(t), γ(t): the construction is in a companion paper, and the matrices are available only from the author.
- The numerical values of the measured eigenvalue-distribution benchmarks (KS distances of Table 4 and Figure 6): they depend on the measured samples, which are the replication's own (see Experiment 9 for the per-criterion verdicts).
- Paper's Figure 2 first-lag value labelled τ = 0 is not compared: S(t, 0) = 0 identically and the replication starts at τ = 1.
