#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_04
#$ -o logs/04_train_models.out
#$ -pe smp 24

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 4, retraining (Option B)
# Models K-T x 2 training sets x REPEATS seeds, side by side, one thread each.
# With 5 repeats: 100 models, roughly a day or two on 24 slots. Restartable (finished models are kept).
#
# Run on its own, from the replication folder:   qsub sge/04_train_models.sh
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
REPEATS=${REPEATS:-5}
python code/04_train_models.py --repeats $REPEATS --workers $NP --threads 1

echo "End      : $(date)"
conda deactivate
