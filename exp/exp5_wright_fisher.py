"""Mean-reverting Wright-Fisher diffusion: equilibrium trade-off (Table 5), simulation, calibration of the time scale
and comparison with the measurements (Appendix D.2).

Run: python -m exp.exp5_wright_fisher [--n-paths N]
"""

from pathlib import Path

import numpy as np
import pandas as pd

from exp.exp1_patterns import load_measured_state, measured_patterns
from src import config as cfg
from src.model_runs import model_arg_parser, run_and_save
from src.models_matrix import wf_equilibrium_statistics

PAPER_TABLE5 = {  # r: (s.d. of correlations, min eig, max eig, skewness, KS to semicircle, |lambda|max of S0)
    1.0: (0.210, -1.00, 3.38, 0.94, 0.192, 10.1), 1.5: (0.178, -1.00, 2.69, 0.79, 0.142, 8.4),
    3.0: (0.127, -0.91, 1.85, 0.56, 0.085, 5.8), 6.0: (0.090, -0.74, 1.23, 0.40, 0.054, 4.1),
    13.0: (0.061, -0.55, 0.79, 0.27, 0.033, 2.8), 30.0: (0.040, -0.39, 0.50, 0.18, 0.024, 1.8),
}


def table5() -> pd.DataFrame:
    """Equilibrium statistics for each r of Table 5 with a = WF_A and k = r (K - 2) a^2 / 2."""
    omega0 = np.array(cfg.OMEGA0_PAPER)
    rows = []
    for r in cfg.WF_TABLE5_R:
        k = r * (cfg.K_FACTORS - 2) * cfg.WF_A ** 2 / 2.0
        relax = 1.0 / (2.0 * k)
        du = relax / cfg.WF_EQ_STEPS_PER_RELAXATION
        st = wf_equilibrium_statistics(r, cfg.WF_A, cfg.K_FACTORS, omega0, cfg.WF_EQ_PATHS, du,
                                       cfg.WF_EQ_BURN_IN * relax, cfg.WF_EQ_SAMPLES, cfg.WF_EQ_SAMPLE_EVERY * relax, cfg.SEED)
        p = PAPER_TABLE5[r]
        rows.append({**st, "paper_corr_std": p[0], "paper_eig_min": p[1], "paper_eig_max": p[2], "paper_skewness": p[3],
                     "paper_ks_semicircle": p[4], "paper_lmax_S0": p[5]})
    return pd.DataFrame(rows).set_index("r")


def main() -> None:
    args = model_arg_parser(__doc__).parse_args()
    Path(cfg.RESULTS_DIR).mkdir(exist_ok=True)
    t5 = table5()
    t5.to_csv(Path(cfg.RESULTS_DIR) / "exp5_table5.csv")
    print(t5.round(3).to_string())
    C = load_measured_state()["C"]
    out = run_and_save("wright_fisher", C, measured_patterns(C), args.n_paths, "exp5_wright_fisher")
    for config, res in out.items():
        print(config, "u", res["param"], "mean |lambda|max(S0)", res["mean_lmax_S0"])


if __name__ == "__main__":
    main()
