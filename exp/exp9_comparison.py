"""Head-to-head comparison of the six diffusion models on the 21 criteria and ranking by mean rank (Table 4, Figure 6).

Reads the summary tables written by exp3..exp8 (each model calibrated on the same target) and ranks the models.
Run: python -m exp.exp9_comparison   (after the six model experiments)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as cfg  # noqa: E402
from src.evaluation import mean_ranks  # noqa: E402

PREFIX = {"stochastic_fcl": "exp3_stochastic_fcl", "wishart": "exp4_wishart", "wright_fisher": "exp5_wright_fisher",
          "gram_schmidt": "exp6_gram_schmidt", "kac_walk": "exp7_kac_walk", "sde_rotations": "exp8_sde_rotations"}
_KINDS = ("S0", "S1", "S2")
_LAGS = (1, 10, 30)
COLUMNS = ([f"err_lmax_{k}" for k in _KINDS] + [f"ks_{k}_tau{t}" for k in _KINDS for t in _LAGS]
           + [f"ksr_{k}_tau{t}" for k in _KINDS for t in _LAGS])
# Table 4 (errors on |lambda|max, KS at tau = 1, 10, 30 for S0, S1, S2) and Figure 6 (rescaled KS), in COLUMNS order
PAPER = {
    "stochastic_fcl": [0.05, 0.04, 0.18, 0.14, 0.03, 0.04, 0.11, 0.03, 0.03, 0.15, 0.07, 0.05,
                       0.069, 0.025, 0.026, 0.075, 0.031, 0.023, 0.062, 0.049, 0.039],
    "wishart": [0.07, 0.11, 0.19, 0.18, 0.16, 0.17, 0.16, 0.12, 0.15, 0.28, 0.24, 0.25,
                0.110, 0.136, 0.161, 0.077, 0.075, 0.123, 0.093, 0.077, 0.094],
    "wright_fisher": [0.07, 9.0, 0.44, 0.23, 0.15, 0.18, 0.25, 0.22, 0.26, 0.36, 0.28, 0.31,
                      0.108, 0.108, 0.156, 0.114, 0.146, 0.504, 0.088, 0.072, 0.097],
    "gram_schmidt": [0.05, 0.33, 0.66, 0.16, 0.07, 0.06, 0.16, 0.07, 0.07, 0.28, 0.16, 0.18,
                     0.080, 0.040, 0.043, 0.079, 0.043, 0.026, 0.050, 0.039, 0.051],
    "kac_walk": [0.09, 0.34, 0.71, 0.20, 0.08, 0.06, 0.19, 0.08, 0.07, 0.21, 0.19, 0.19,
                 0.225, 0.041, 0.045, 0.221, 0.040, 0.029, 0.199, 0.041, 0.058],
    "sde_rotations": [0.13, 0.34, 0.66, 0.18, 0.08, 0.06, 0.18, 0.08, 0.06, 0.33, 0.20, 0.16,
                      0.076, 0.037, 0.041, 0.075, 0.037, 0.026, 0.036, 0.051, 0.052],
}


def load_config_table(config: str) -> pd.DataFrame:
    """Criteria of the six models (rows) for one benchmark configuration ('measured' or 'paper')."""
    rows = {}
    for model, prefix in PREFIX.items():
        path = Path(cfg.RESULTS_DIR) / f"{prefix}_summary.csv"
        rows[model] = pd.read_csv(path, index_col="config").loc[config, COLUMNS]
    return pd.DataFrame(rows).T.astype(float)


def heatmap(table: pd.DataFrame, path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(15, 3.8))
    shown = np.log10(table.clip(lower=1e-3).to_numpy())
    im = ax.imshow(shown, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(table.index)), table.index)
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            ax.text(j, i, f"{table.iat[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
    fig.colorbar(im, label="log10 criterion")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    results = Path(cfg.RESULTS_DIR)
    paper = pd.DataFrame(PAPER, index=COLUMNS).T
    paper_ranks = mean_ranks(paper)
    summary = pd.DataFrame({"paper_mean_rank_reported": pd.Series(cfg.PAPER_MEAN_RANK),
                            "paper_mean_rank_from_table4": paper_ranks})
    for config in ("measured", "paper"):
        table = load_config_table(config)
        table.to_csv(results / f"exp9_criteria_{config}_benchmarks.csv")
        summary[f"mean_rank_{config}_benchmarks"] = mean_ranks(table)
        summary[f"mean_rank_{config}_benchmarks_lmax_ks_only"] = mean_ranks(table[COLUMNS[:12]])
        heatmap(table, str(results / f"exp9_heatmap_{config}_benchmarks.png"), f"21 criteria, {config} benchmarks")
    paper.to_csv(results / "exp9_criteria_paper_reported.csv")
    summary.sort_values("paper_mean_rank_reported").to_csv(results / "exp9_mean_ranks.csv")
    print(summary.sort_values("paper_mean_rank_reported").round(2).to_string())


if __name__ == "__main__":
    main()
