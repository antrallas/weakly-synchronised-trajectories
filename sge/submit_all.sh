#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332): submit the steps to SGE as a chain.
# Each job waits for the ones it needs (-hold_jid). Run from anywhere:
#
#   bash sge/submit_all.sh          # Option A and Option B (default)
#   bash sge/submit_all.sh A        # Option A only (about 2 hours on 24 slots)
#   bash sge/submit_all.sh B        # Option B only (steps 1-3 must have run)
#
#   [0 import archive] -> 1 ICs -> 2 trajectories -> 3 published KOP set
#        Option A: 5 predict (archived) -> 6 -> 7 -> 8
#        Option B: 4 retrain (REPEATS seeds) -> 5 predict (retrained) -> 6 -> 7 -> 8
#
# Step 0 only runs if archive/MANIFEST.csv is missing (the archive ships with the repository).
# A step that fails exits with code 100, which keeps the steps after it on hold: delete them
# with qdel, fix the problem, and resubmit. Logs: logs/ in the replication folder.
# Site options: sge/site.sh (QSUB_OPTS, e.g. e-mail and node exclusions; CONDA_ENV).
# =============================================================================
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WHAT=${1:-AB}
REPEATS=${REPEATS:-5}
[ -f "$ROOT/sge/site.sh" ] && source "$ROOT/sge/site.sh"
CONDA_ENV=${CONDA_ENV:-Research2024}
mkdir -p "$ROOT/logs"
cd "$ROOT"

sub() {   # sub <hold job ids, comma-separated or empty> <log name> <script> [extra -v vars]
    local hold=$1 tag=$2 script=$3 vars="ROOT=$ROOT,CONDA_ENV=$CONDA_ENV${4:+,$4}"
    local args="-terse -cwd -o $ROOT/logs/${tag}.out -v $vars $QSUB_OPTS"
    [ -n "$hold" ] && args="$args -hold_jid $hold"
    qsub $args "$ROOT/sge/$script"
}

data=""; a8=""
if [[ "$WHAT" == *A* ]]; then
    if [ -f archive/MANIFEST.csv ]; then
        echo "  0 import archive      skipped (archive/MANIFEST.csv present)"; j0=""
    else
        j0=$(sub ""  00_import_archive        00_import_archive.sh);        echo "  0 import archive      job $j0"
    fi
    j1=$(sub "$j0" 01_generate_ics          01_generate_ics.sh);          echo "  1 initial conditions  job $j1"
    j2=$(sub $j1  02_generate_trajectories  02_generate_trajectories.sh); echo "  2 trajectories        job $j2"
    j3=$(sub $j2  03_published_kop_set      03_published_kop_set.sh);     echo "  3 published KOP set   job $j3"
    a5=$(sub $j3  05_predict_A              05_predict.sh RUNS=archived); echo "  A5 predict (archived) job $a5"
    a6=$(sub $a5  06_relative_error_A       06_relative_error.sh);        echo "  A6 relative error     job $a6"
    a7=$(sub $a6  07_prediction_horizon_A   07_prediction_horizon.sh);    echo "  A7 horizons           job $a7"
    a8=$(sub $a7  08_table5_A               08_table5.sh);                echo "  A8 Table 5 (A)        job $a8"
    data=$j3
fi
if [[ "$WHAT" == *B* ]]; then
    b4=$(sub "$data" 04_train_models        04_train_models.sh REPEATS=$REPEATS);          echo "  B4 retrain             job $b4"
    hold=$b4; [ -n "$a8" ] && hold="$b4,$a8"
    b5=$(sub $hold 05_predict_B             05_predict.sh RUNS=retrained,REPEATS=$REPEATS); echo "  B5 predict (retrained) job $b5"
    b6=$(sub $b5   06_relative_error_B      06_relative_error.sh);     echo "  B6 relative error      job $b6"
    b7=$(sub $b6   07_prediction_horizon_B  07_prediction_horizon.sh); echo "  B7 horizons            job $b7"
    b8=$(sub $b7   08_table5_B              08_table5.sh);             echo "  B8 Table 5 (A and B)   job $b8"
fi
echo "Follow progress with: qstat -u $USER    and    tail -f $ROOT/logs/*.out"
