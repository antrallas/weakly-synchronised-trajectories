#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_08
#$ -o logs/08_table5.out
#$ -pe smp 1

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 8, Table 5 and data checks
# Option A and (when available) Option B against the published Table 5; data checks; LaTeX report.
#
# Run on its own, from the replication folder:   qsub sge/08_table5.sh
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
python code/08_table5.py

echo "End      : $(date)"
conda deactivate
