#!/bin/bash
# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
# =============================================================================
# Replication of Table 5, KOP paper (CNSNS 162, 110332): run the steps on one machine,
# without a cluster. Steps run in order; a failed step stops the script.
#
#   bash run_local.sh A          # Option A: reproduce Table 5 from the archived models
#   bash run_local.sh AB         # and Option B: retrain (5 seeds x 20 models; days on a laptop)
#
# WORKERS (default: number of cores) sets the processes per step; REPEATS (default 5) the
# retraining seeds. Step 2 generates 11,000 trajectories with a 5,000-time-unit transient:
# about 75 minutes on 24 cores, so expect several hours on a laptop. It is restartable.
# =============================================================================
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
WHAT=${1:-A}
NP=${WORKERS:-$(python -c "import os; print(os.cpu_count())")}
REPEATS=${REPEATS:-5}
mkdir -p logs
step() { echo; echo "=== $1  [$(date)]"; shift; "$@"; }

[ -f archive/MANIFEST.csv ] || step "0 import archive" python code/00_import_archive.py
step "1 initial conditions" python code/01_generate_ics.py -n 10000 -s 42 -d baseline
step "1 initial conditions" python code/01_generate_ics.py -n 1000  -s 42 -d baseline
step "2 trajectories (10,000)" python code/02_generate_trajectories.py -i IC_x0_10000_baseline.json -p IC_x0_10000_LP_P -o IC_x0_10000_TTs -n $NP
step "2 trajectories (1,000)"  python code/02_generate_trajectories.py -i IC_x0_1000_baseline.json  -p IC_x0_1000_LP_P  -o IC_x0_1000_TTs  -n $NP
step "3 published KOP set" python code/03_published_kop_set.py
if [[ "$WHAT" == *A* ]]; then
    step "A5 predict (archived)" python code/05_predict.py --runs archived --workers $NP
fi
if [[ "$WHAT" == *B* ]]; then
    step "B4 retrain" python code/04_train_models.py --repeats $REPEATS --workers $NP --threads 1
    step "B5 predict (retrained)" python code/05_predict.py --runs retrained --repeats $REPEATS --workers $NP
fi
step "6 relative error" python code/06_relative_error.py
step "7 prediction horizons" python code/07_prediction_horizon.py
step "8 Table 5" python code/08_table5.py
echo; echo "Done. Results: results/Table5_summary.txt, results/Table5_report.pdf"
