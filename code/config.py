# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Settings for the replication of Table 5 of

    Miller, Bartlett & Antonopoulos, "Chaotic prediction using weakly-synchronised trajectories
    and machine learning", CNSNS 162 (2026) 110332.

Two routes to Table 5:

  Option A  - reproduce the published numbers: the 20 archived models (archive/models/) are run
              on regenerated data. Nothing in this route is random.
  Option B  - retrain the models: Models K-T are rebuilt from Table 2 and trained, with the
              settings that produced the archived models, on the same two training sets, with
              N_REPEATS seeds each. The published values are compared with the spread across seeds.

Each value below is the one used for the paper: from its original code, or from the paper itself.
Only step 0 (code/00_import_archive.py) reads outside ROOT; everything else stays inside it.
"""

from pathlib import Path

# ----------------------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive"
DATA = ROOT / "data"
MODELS = ROOT / "models"
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

# The project the archived files are copied from (step 0 only).
SOURCE_PROJECT = Path("~/1_KOPResearchProject").expanduser()

# ----------------------------------------------------------------------------- Lorenz system
SIGMA, BETA, RHO = 10.0, 8.0 / 3.0, 28.0
DT = 0.01
T1 = 5000                                      # transient (500,000 points)
T2 = 20                                        # trajectory length (2,002 points)
PERTURB_X = 10e-2                              # PERTURB = 10e-2 (= 0.1) added to x after T1

# ----------------------------------------------------------------------------- data sets
SEED_BASELINE = 42      # training set: seed 42, "baseline"
N_POOL = 10000          # the pool the KOP set was drawn from (IC_x0_10000_TTs.json)
N_TRAIN = 1000          # trajectories per training set
KOP_THRESHOLD = 0.053   # paper: R < 0.053

# The published KOP-filtered set: the starting states of its 1,000 trajectories, as written by the
# selection on 10 May 2025 (draw 10). Step 3 finds their keys in the regenerated pool.
PUBLISHED_KOP_STARTS = "selected_trajectories_iter10_ics.json"
# The file the KOP-filtered models were trained on; step 3 checks the
# regenerated set against it.
PUBLISHED_KOP_TRAINING_FILE = "selected_trajectories_iter10_1000_TTs.json"

# ----------------------------------------------------------------------------- archived models (Option A)
MODEL_LETTERS = "KLMNOPQRST"
ARCHIVED_MODEL_FILES = {
    "unfiltered": "ann_x0_1000_MSE_Epochs365_model-27012025-Model{L}.keras",          # Jan 2025
    "kop":        "ann_x0_1000_MSE_Epochs365_model-09052025-LowPLV-Model{L}.keras",   # May 2025
}

# ----------------------------------------------------------------------------- training (Option B)
# The settings that trained the archived models (May 2025):
#   pairs from trajectories in ascending key order; first round(0.8 * pairs) train, the rest validate
#   Dense(w1, a1, input_dim=3) -> Dense(w2, a2) -> Dense(3, linear); loss MSE
#   fit: 365 epochs, batch 32, validation_data = held-out pairs (reported only),
#   EarlyStopping(monitor='loss', patience=5) - training loss, final weights kept
EPOCHS = 365
BATCH_SIZE = 32
PATIENCE = 5
TRAIN_FRACTION = 0.8
EARLY_STOPPING_MONITOR = "loss"
RESTORE_BEST_WEIGHTS = False

# Retraining repeats. Repeat r of model k uses seed TRAIN_SEED + 100 * r + k, the same for both
# training sets, so the two sets are compared with the same starting weights.
N_REPEATS = 5
TRAIN_SEED = 20261220

# Models K-T: paper Table 2 (= archive/config/top10_1000TT_MSE.json; step 8 checks this).
# Layer 1 units, layer 2 units, activation 1, activation 2, learning rate, optimiser.
MODEL_CONFIGS = [
    (15, 30, "sigmoid", "tanh",    1e-4, "nadam"),   # K
    (25, 25, "softmax", "relu",    1e-4, "nadam"),   # L
    (25, 25, "sigmoid", "tanh",    1e-4, "nadam"),   # M
    (30, 20, "softmax", "tanh",    1e-4, "nadam"),   # N
    (25, 30, "sigmoid", "sigmoid", 1e-4, "adam"),    # O
    (25, 20, "sigmoid", "sigmoid", 1e-4, "nadam"),   # P
    (30, 30, "softmax", "relu",    1e-4, "nadam"),   # Q
    (15, 30, "sigmoid", "tanh",    1e-4, "nadam"),   # R
    (30, 30, "sigmoid", "tanh",    1e-4, "adam"),    # S
    (25, 30, "tanh",    "tanh",    1e-4, "nadam"),   # T
]

# ----------------------------------------------------------------------------- prediction
# The perturbation is added to x, y and z of each start.
# Table 5 is labelled "perturbation level 10^-5"; the code that produced it wrote 10e-5 = 1e-4.
PRED_PERTURB = 1e-4
T_PRED = 20
LLE = 0.9036                    # largest Lyapunov exponent
ERROR_THRESHOLD = 0.4           # first E >= 0.4 - 1e-10

# ----------------------------------------------------------------------------- the two arms of Table 5
SETS = {
    "unfiltered": {"trajectories": f"IC_x0_{N_TRAIN}_TTs", "starts": f"IC_x0_{N_TRAIN}_LP_P",
                   "label": "Unfiltered data"},
    "kop":        {"trajectories": f"IC_x0_{N_TRAIN}_KOP_TTs", "starts": f"IC_x0_{N_TRAIN}_KOP_LP_P",
                   "label": "KOP-filtered data (R < 0.053)"},
}

# Model runs: "archived" (Option A) and "retrained_r1" ... (Option B).
ARCHIVED_RUN = "archived"


def retrained_runs(n=None):
    return [f"retrained_r{r}" for r in range(1, (N_REPEATS if n is None else n) + 1)]


def model_file(run, set_name, letter):
    """Where the model of a run is (archived: archive/models/<set>/; retrained: models/<run>/<set>/)."""
    if run == ARCHIVED_RUN:
        return ARCHIVE / "models" / set_name / ARCHIVED_MODEL_FILES[set_name].format(L=letter)
    return MODELS / run / set_name / f"Model{letter}.keras"


# ----------------------------------------------------------------------------- published Table 5
# (unfiltered mean, unfiltered SD, KOP mean, KOP SD), Lyapunov times
TABLE5 = {
    "K": (3.34, 1.32, 2.19, 1.04),
    "L": (2.36, 0.98, 2.83, 1.25),
    "M": (3.10, 1.43, 2.03, 0.90),
    "N": (2.40, 0.91, 2.63, 1.30),
    "O": (2.47, 1.19, 2.14, 1.02),
    "P": (2.64, 1.19, 1.86, 0.88),
    "Q": (2.27, 1.26, 2.89, 1.20),
    "R": (2.32, 1.12, 3.09, 1.29),
    "S": (1.97, 0.92, 2.91, 1.19),
    "T": (3.91, 1.44, 1.97, 1.17),
}
