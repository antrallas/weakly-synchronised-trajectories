#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_02
#$ -o logs/02_generate_trajectories.out
#$ -pe smp 24

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 2, trajectories
# RK45 to T1 = 5000, x += 0.1, then 2,002 states over T2 = 20; for the 10,000 and the 1,000.
# About 75 min for the 10,000 and 8 min for the 1,000 on 24 slots. Restartable.
#
# Run on its own, from the replication folder:   qsub sge/02_generate_trajectories.sh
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
python code/02_generate_trajectories.py -i IC_x0_10000_baseline.json -p IC_x0_10000_LP_P -o IC_x0_10000_TTs -n $NP
python code/02_generate_trajectories.py -i IC_x0_1000_baseline.json  -p IC_x0_1000_LP_P  -o IC_x0_1000_TTs  -n $NP

echo "End      : $(date)"
conda deactivate
