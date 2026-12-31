#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_06
#$ -o logs/06_relative_error.out
#$ -pe smp 1

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 6, relative error
# E(t) = |x_true - x_pred| / |x_true| for every model found in predictions/. Minutes.
#
# Run on its own, from the replication folder:   qsub sge/06_relative_error.sh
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
python code/06_relative_error.py

echo "End      : $(date)"
conda deactivate
