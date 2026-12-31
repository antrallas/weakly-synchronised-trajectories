#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
#
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -q all.q
#$ -N KOPrep_00
#$ -o logs/00_import_archive.out
#$ -pe smp 1

# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332) - step 0, import the archived files
# Copies the 20 archived models, the published KOP set, the small IC files, the tuning result
# and the original training/prediction scripts from the project that produced the paper (config.SOURCE_PROJECT) into archive/,
# with a manifest of checksums. The only step that reads outside this folder. A minute or two.
#
# Run on its own, from the replication folder:   qsub sge/00_import_archive.sh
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
python code/00_import_archive.py

echo "End      : $(date)"
conda deactivate
