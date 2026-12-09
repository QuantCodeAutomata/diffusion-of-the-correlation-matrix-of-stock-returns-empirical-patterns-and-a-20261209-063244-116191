#!/usr/bin/env bash
# Runs the tests and every experiment from the repository root. Requires DATALOADER_API_KEY and MASSIVE_API_KEY (see .env.example).
set -euo pipefail
python -m pytest -m "not market_data"
python -m exp.exp1_patterns
python -m exp.exp2_variogram
python -m exp.exp3_stochastic_fcl
python -m exp.exp4_wishart
python -m exp.exp5_wright_fisher
python -m exp.exp6_gram_schmidt
python -m exp.exp7_kac_walk
python -m exp.exp8_sde_rotations
python -m exp.exp9_comparison
