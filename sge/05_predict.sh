#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_05
#$ -o logs/05_predict.out
#$ -pe smp 24

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 5, prediction
# RUNS=archived (Option A, the 20 archived models) or RUNS=retrained (Option B). Under an hour.
# Usage: qsub -v RUNS=archived sge/05_predict.sh
#
# Run on its own, from the replication folder:   qsub sge/05_predict.sh
# Run everything:   bash sge/submit_all.sh
# Site options (e-mail, node exclusions) go in sge/site.sh; the conda environment in CONDA_ENV.
# =============================================================================

ROOT=${ROOT:-${SGE_O_WORKDIR:-$(pwd)}}       # the replication folder (submit from it, or pass -v ROOT=...)
NP=${NSLOTS:-24}
source activate ${CONDA_ENV:-Research2024}
cd $ROOT
echo "Start    : $(date)   host $(hostname)   slots $NP"
set -e
trap 'echo "  step failed: later steps stay on hold (exit 100)"; exit 100' ERR
RUNS=${RUNS:-all}
REPEATS=${REPEATS:-5}
python code/05_predict.py --runs $RUNS --repeats $REPEATS --workers $NP --threads 1

echo "End      : $(date)"
conda deactivate
