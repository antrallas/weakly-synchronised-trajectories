#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_07
#$ -o logs/07_prediction_horizon.out
#$ -pe smp 1

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 7, prediction horizons
# First E >= 0.4 in Lyapunov times; mean and SD per model; plots for the archived models. Minutes.
#
# Run on its own, from the replication folder:   qsub sge/07_prediction_horizon.sh
# Run everything:   bash sge/submit_all.sh
# Site options (e-mail, node exclusions) go in sge/site.sh; the conda environment in CONDA_ENV.
# =============================================================================

ROOT=${ROOT:-${SGE_O_WORKDIR:-$(pwd)}}       # the replication folder (submit from it, or pass -v ROOT=...)
NP=${NSLOTS:-1}
source activate ${CONDA_ENV:-Research2024}
cd $ROOT
echo "Start    : $(date)   host $(hostname)   slots $NP"
set -e
trap 'echo "  step failed: later steps stay on hold (exit 100)"; exit 100' ERR
python code/07_prediction_horizon.py

echo "End      : $(date)"
conda deactivate
