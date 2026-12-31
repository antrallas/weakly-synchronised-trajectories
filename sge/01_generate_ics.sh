#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_01
#$ -o logs/01_generate_ics.out
#$ -pe smp 1

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 1, initial conditions
# Seed 42, uniform in [-15,15)^3: 10,000 starts (KOP pool) and 1,000 starts (unfiltered set). Seconds.
#
# Run on its own, from the replication folder:   qsub sge/01_generate_ics.sh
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
python code/01_generate_ics.py -n 10000 -s 42 -d baseline
python code/01_generate_ics.py -n 1000  -s 42 -d baseline

echo "End      : $(date)"
conda deactivate
