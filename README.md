# Replication of Table 5: KOP paper

Miller, Bartlett & Antonopoulos, "Chaotic prediction using weakly-synchronised trajectories and
machine learning", *Communications in Nonlinear Science and Numerical Simulation* 162 (2026) 110332.
https://doi.org/10.1016/j.cnsns.2026.110332

Author: Anthony S. Miller, University of Essex  
Date: 17/10/2025

This folder reproduces Table 5 of the paper from scratch, in two ways:

| | Option A: reproduce the published numbers | Option B: retrain the models |
|---|---|---|
| Models | the 20 trained models behind Table 5 (`archive/models/`) | Models K-T rebuilt from Table 2 and retrained, 5 seeds each |
| Training sets | - | the paper's two sets: the unfiltered 1,000 and the published KOP-filtered set |
| Random steps | none | initial weights and shuffling (seeded and recorded) |
| Question answered | does the code with the published models give Table 5? | do newly trained models give the same conclusion? |

All data are regenerated from the published seeds; only the files that cannot be regenerated are
stored, in `archive/`.

## Results

The results of the run on the Essex Ceres cluster are in `results/`. The headline files are
`Table5_summary.txt` and `Table5_report.pdf`, plus `Table5_per_run.pdf` if present.

**Data.** The regenerated initial conditions, trajectories and training sets match the archived
files bit for bit. The published KOP-filtered set is identified exactly in the regenerated pool and
is bit-identical to the file its models were trained on. Its KOP (as calculated in the paper's code)
stays below 0.053, with a maximum of 0.0483.

**Option A.** The archived models reproduce Table 5: 39 of 40 values agree to two decimals, and the
largest difference is 0.0085 Lyapunov times (LT). The same five models improve with KOP
filtering (L, N, Q, R, S).

**Option B.** Retraining the same architectures on the same training sets, five times with
different seeds, does not reproduce the per-model improvements:
- each run has 2-4 of 10 models improving, and which models improve changes from run to run;
- no model improves in more than 3 of the 5 runs, and R and S (the largest gains in Table 5)
  improve in none;
- averaged over the models, the effect is close to zero in every run, as it is in the paper.

The improvements in Table 5 belong to the particular trained models, not to the architectures or
to the KOP selection of the training set.

## Running it

Requirements: Python with NumPy, SciPy, pandas, matplotlib, h5py and TensorFlow (`environment.yml`
gives the versions that produced the paper; newer versions give identical results). You need about
10 GB of free disk space.

**On one machine:**
```
bash run_local.sh A          # Option A
bash run_local.sh AB         # Options A and B
```

**On an SGE cluster** (edit `sge/site.sh` for your conda environment and qsub options first):
```
bash sge/submit_all.sh A     # Option A: about 2 hours on 24 slots
bash sge/submit_all.sh AB    # Options A and B: a day or two
```
A step that fails exits with code 100, which keeps the later SGE jobs on hold. Logs go to `logs/`.

The 100 retrained models of the Ceres run are included in `models/`. Step 4 skips models that
already exist, so to retrain them yourself, move `models/retrained_r*` aside first.

Time is dominated by step 2, which generates 11,000 trajectories with a transient of 5,000 time
units: about 75 minutes on 24 cores, several hours on a laptop. Step 2 is restartable. Option B
trains 100 networks for up to 365 epochs each.

## Steps

```
[0 import archive] -> 1 initial conditions -> 2 trajectories -> 3 published KOP set
     Option A:  5 predict (archived models) -> 6 relative error -> 7 horizons -> 8 Table 5
     Option B:  4 retrain (5 seeds) -> 5 predict (retrained) -> 6 -> 7 -> 8
```

| Step | Script | What it does |
|---|---|---|
| 0 | `00_import_archive.py` | (authors only) copies the archived files from the original project into `archive/`, with `MANIFEST.csv`; skipped when `archive/` is present |
| 1 | `01_generate_ics.py` | seed 42: 10,000 starts (the pool the KOP set was drawn from) and 1,000 (the unfiltered set) |
| 2 | `02_generate_trajectories.py` | RK45 to T1 = 5000, x += 0.1, then 2,002 states over T2 = 20 |
| 3 | `03_published_kop_set.py` | identifies the published KOP set in the regenerated pool and recomputes its KOP |
| 4 | `04_train_models.py` | Option B: Models K-T on both sets, 5 seeds, with the settings that trained the archived models |
| 5 | `05_predict.py` | each model from its own training starts + 1e-4, 2,001 steps; RK45 ground truth |
| 6 | `06_relative_error.py` | E(t) = \|x_true - x_pred\| / \|x_true\| |
| 7 | `07_prediction_horizon.py` | PH = first E >= 0.4, in Lyapunov times (x 0.9036); mean and SD per model |
| 8 | `08_table5.py` | Options A and B against the published Table 5, data checks, LaTeX report |

All settings are in `code/config.py`, with the source of each one.

## What is in the repository, and what is regenerated

| Path | In the repository | Regenerated |
|---|---|---|
| `code/`, `sge/`, `run_local.sh` | yes | - |
| `archive/models/` | the 20 published models (`.keras`, ~45 kB each) | - |
| `archive/data/` | the published KOP set's starting states; the published initial conditions and starts, used to check the regeneration | the two large training files (179 and 123 MB): steps 1-3 rebuild them, and `MANIFEST.csv` holds their checksums |
| `archive/config/` | the tuning result behind Table 2 | - |
| `models/retrained_r*/` | the 100 retrained models of Option B, and their training results | by step 4 (seeded) |
| `data/`, `predictions/` | - | steps 1-3 and 5-6 (about 10 GB) |
| `results/` | the summaries, tables and reports of the Ceres run | steps 3, 7 and 8 |

**The archived models.** `archive/models/unfiltered/` holds
`ann_x0_1000_MSE_Epochs365_model-27012025-Model{K..T}.keras` (January 2025), and
`archive/models/kop/` holds `ann_x0_1000_MSE_Epochs365_model-09052025-LowPLV-Model{K..T}.keras`
(May 2025). "LowPLV" is the KOP-filtered set; an early version of the code called the KOP "PLV".
The files were written by TensorFlow 2.12. Keras 3 cannot open them under the `.keras` name, so
`05_predict.py` loads them through a temporary `.h5` copy; the weights are the same.

**The published KOP set.** The draw that produced it was not seeded, so it cannot be drawn again.
It saved the starting state of each of its 1,000 trajectories
(`archive/data/selected_trajectories_iter10_ics.json`). Each equals exactly one row of the
regenerated pool's starting states, so step 3 recovers the keys with no ambiguity.

## Training settings (Option B)

As used to train the archived models:
- one-step pairs, with trajectories in ascending key order;
- the first `round(0.8 x pairs)` pairs train; the rest are validation data, which is reported but not used;
- batch 32, up to 365 epochs;
- `EarlyStopping(monitor='loss', patience=5)`: training loss, and the final weights are kept.

Repeat r of model k is seeded with `TRAIN_SEED + 100 r + k`, the same seed for both training sets,
so the two sets are compared from the same initial weights. The archived models were trained
without a seed, so no retraining recovers their weights.

## How this code differs from the original code

This code is a tidied version of the code that produced the paper. None of the changes alters
the calculations.

- **Tuning and the epoch study are not rerun.** Their results are Table 2 and the 365 epochs;
  step 8 checks `config.py` against the archived `top10_1000TT_MSE.json`.
- **Prediction runs all 1,000 starts at once** instead of one `model.predict` call per start per
  step. A dense network computes each row separately, so only round-off changes. For 5 starts per
  archived model, step 5 also runs the original loop; step 8 reports the difference.
- **Results are stored as `.npy` arrays** rather than one text file per start.
- **The prediction perturbation is 1e-4.** Table 5 is labelled 10^-5, but the code that produced
  it wrote `10e-5`, which is 1e-4.

Round-off can differ between machines: a start whose error sits right at the 0.4 threshold can
move by one time step. This changes a model's mean prediction horizon by at most about 0.01 LT.

## Folder layout

```
code/         steps 0-8, config.py, common.py
sge/          one SGE driver per step, submit_all.sh, site.sh
archive/      the files that cannot be regenerated, MANIFEST.csv
data/         regenerated initial conditions and trajectories, the published KOP set   (steps 1-3)
models/       retrained models: models/retrained_r<r>/<set>/                           (step 4)
predictions/  groundtruth/, and <run>/<set>/ predictions and relative errors           (steps 5-6)
results/      kop_set/, ph_summary.csv, Table 5 files                                  (steps 3, 7, 8)
logs/         one log per step
```
