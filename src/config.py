"""Experiment parameters. Each variable: meaning, unit, source."""

# ---------------------------------------------------------------- general
SEED = 20240607  # random seed for all simulations; not specified in the paper
K_FACTORS = 23  # number of market-neutral risk factors (Section 2.1)
LAGS = list(range(1, 51))  # time lags tau in trading days (Section 2.2)
LAGS_KS = (1, 10, 30)  # lags of the eigenvalue distributions compared with the data (Section 4.3)
CALIBRATION_TARGET_PAPER = 7.57  # average over tau of |lambda|max of S^0, measured by the authors (Section 4.2)
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures
SCRATCH_DIR = "/tmp/qca_results"  # series-level intermediate arrays; never inside the repository

# Unconditional eigenvalues Omega_0 reported in the paper, descending (Table 2)
OMEGA0_PAPER = [
    22.66, 12.64, 8.77, 6.91, 5.36, 4.42, 3.63, 3.10, 2.64, 2.16, 1.81, 1.57,
    1.37, 1.21, 1.09, 0.99, 0.92, 0.86, 0.81, 0.75, 0.70, 0.65, 0.60,
]

# Measured |lambda|max(tau) at tau = 10, 20, 30, 40, 50 (Figure 2 table, data column)
PAPER_LMAX_TAUS = [10, 20, 30, 40, 50]
PAPER_LMAX_S0 = [5.5, 7.7, 8.9, 9.7, 10.1]
PAPER_LMAX_S1 = [4.0, 5.8, 6.8, 7.6, 8.1]
PAPER_LMAX_S2 = [0.86, 1.18, 1.36, 1.49, 1.60]
# Measured effective number of directions at tau = 1, 10, 30 (Table 3, data row)
PAPER_NEFF_S0 = [8.2, 7.6, 7.1]
PAPER_NEFF_S1 = [9.2, 8.9, 8.1]
PAPER_NEFF_S2 = [14.0, 14.0, 13.2]

# ---------------------------------------------------------------- exp_1 / exp_2: estimation of C_p(t)
UNIVERSE_SIZE = 500  # number of most liquid US stocks (Section 2.1)
UNIVERSE_AS_OF = "2013-01-02"  # first day of the sample; liquidity measured on the 20 days before (not specified in the paper)
SAMPLE_START = "2013-01-02"  # first trading day of the sample (Section 2.1)
SAMPLE_END = "2018-12-31"  # last day of the sample (Section 2.1)
ALPHA_C = 1.0 / 5.0  # EMA rate per day of the three filters, period five days (Appendix B)
BARS_PER_DAY_PAPER = 72  # average number of five-minute returns per day in the paper (Appendix B)
BURN_IN_DAYS = 30  # initial days discarded while the three EMAs warm up; not specified in the paper
FUNDAMENTALS_LAG_DAYS = 60  # reporting lag added to a fiscal period end before its data is used; not specified in the paper
BETA_WINDOW = 250  # trading days of the rolling regressions for beta and the EUR/USD and 10y-rate sensitivities; not specified in the paper
VOL_WINDOW = 60  # trading days of the daily volatility that scales factor weights; not specified in the paper
MOMENTUM_WINDOW = (252, 21)  # momentum return from t-252 to t-21 trading days; not specified in the paper
REVERSAL_WINDOW = 5  # short-term reversal: return over the last 5 trading days; not specified in the paper
TURNOVER_WINDOW = 20  # trading days over which volume to capitalisation is averaged; not specified in the paper
MIN_STOCKS_PER_FACTOR = 30  # a factor is empty on a day with fewer stocks carrying its characteristic; not specified in the paper
PIT_EXTRA_START = "2011-12-01"  # start of daily history used only to build characteristics

# ---------------------------------------------------------------- exp_2: variogram
VARIOGRAM_TAU0 = 5  # reference time scale of Eq. 10, days (Section 3)
VARIOGRAM_MAX_LAG = 160  # largest lag shown, days (Figure 1 table)
FCL_RELAXATION_DAYS = 60.0  # relaxation time 1/alpha of the FCL dynamics, days (Section 3)

# ---------------------------------------------------------------- exp_3: stochastic-FCL model
FCL_ALPHA = 1.0 / FCL_RELAXATION_DAYS  # mean-reversion rate of the OU processes, per day (Eq. 17)
FCL_N_DAYS = 4000  # length of the simulated series, days (Section 3)
FCL_SIGMA_PAPER = 0.0877  # calibrated sigma reported in Table 1, per sqrt(day)
FCL_SIGMA_BRACKET = (0.01, 0.5)  # root-finding bracket for sigma; not specified in the paper

# ---------------------------------------------------------------- exp_4: Wishart
WISHART_L = 30  # number of Brownian rows L (Appendix D.1)
WISHART_SIGMA_PAPER = 0.0656  # calibrated sigma reported in Table 1
WISHART_SIGMA_BRACKET = (0.005, 1.0)  # root-finding bracket; not specified in the paper

# ---------------------------------------------------------------- common simulation size for exp_4..exp_8
N_PATHS = 2000  # independent paths per model (Appendix D)

# ---------------------------------------------------------------- exp_5: Wright-Fisher
WF_R = 1.0  # trade-off parameter r = 2k/((K-2) a^2) used in the dynamics (Appendix D.2)
WF_A = 0.9  # volatility parameter a of the diffusion (Appendix D.2)
WF_K = 8.51  # mean-reversion strength k (Appendix D.2)
WF_STEPS_PER_DAY = 4  # Euler steps per day (Appendix D.2)
WF_U_PAPER = 0.00119  # calibrated process time per day, Table 1
WF_U_BRACKET = (1e-5, 0.05)  # root-finding bracket; not specified in the paper
WF_TABLE5_R = [1.0, 1.5, 3.0, 6.0, 13.0, 30.0]  # r values of Table 5
WF_EQ_BURN_IN = 5.0  # burn-in before collecting equilibrium statistics, in relaxation times 1/(2k); not specified in the paper
WF_EQ_PATHS = 200  # independent paths of the equilibrium simulation for Table 5; not specified in the paper
WF_EQ_SAMPLES = 20  # snapshots per path; not specified in the paper
WF_EQ_SAMPLE_EVERY = 1.0  # time between snapshots, in relaxation times 1/(2k); not specified in the paper
WF_EQ_STEPS_PER_RELAXATION = 20  # Euler steps per relaxation time 1/(2k); not specified in the paper

# ---------------------------------------------------------------- exp_6: Gram-Schmidt walk
GS_MU = 0.01  # drift towards the identity, per day (Eq. 22)
GS_EPS_PAPER = 0.0198  # calibrated noise amplitude, Table 1
GS_EPS_BRACKET = (1e-3, 0.2)  # root-finding bracket; not specified in the paper

# ---------------------------------------------------------------- exp_7: Kac walk with drift
KAC_ROTATIONS_PER_DAY = 15  # random pairwise rotations per day (Appendix D.3)
KAC_REVERSIONS_PER_DAY = 10  # mean-reverting rotations per day (Appendix D.3)
KAC_G = 0.2  # fraction of the reversion angle applied (Appendix D.3)
KAC_THETA_PAPER = 0.109  # calibrated rotation angle, Table 1
KAC_THETA_BRACKET = (0.005, 0.5)  # root-finding bracket; not specified in the paper

# ---------------------------------------------------------------- exp_8: SDE on rotations
SDE_MU = 0.02  # drift towards symmetric matrices, per day (Eq. 24)
SDE_STEPS_PER_DAY = 5  # Euler steps per day (Appendix D.3)
SDE_EPS_PAPER = 0.0257  # calibrated noise amplitude, Table 1
SDE_EPS_BRACKET = (1e-3, 0.2)  # root-finding bracket; not specified in the paper

# ---------------------------------------------------------------- exp_9: comparison
PAPER_MEAN_RANK = {  # Table 4 / Section 5.3
    "stochastic_fcl": 1.2, "gram_schmidt": 2.8, "sde_rotations": 3.1,
    "kac_walk": 4.1, "wishart": 4.5, "wright_fisher": 5.3,
}
