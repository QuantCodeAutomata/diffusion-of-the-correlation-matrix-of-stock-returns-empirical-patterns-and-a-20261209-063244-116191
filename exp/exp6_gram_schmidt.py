"""Gram-Schmidt random walk on rotation matrices: simulation, calibration of the single free parameter and comparison with the measurements (Appendix D.3).

Run: python -m exp.exp6_gram_schmidt [--n-paths N]
"""

from exp.exp1_patterns import load_measured_state, measured_patterns
from src.model_runs import model_arg_parser, run_and_save


def main() -> None:
    args = model_arg_parser(__doc__).parse_args()
    C = load_measured_state()["C"]
    out = run_and_save("gram_schmidt", C, measured_patterns(C), args.n_paths, "exp6_gram_schmidt")
    for config, res in out.items():
        print(config, "parameter", res["param"], "mean |lambda|max(S0)", res["mean_lmax_S0"])


if __name__ == "__main__":
    main()
