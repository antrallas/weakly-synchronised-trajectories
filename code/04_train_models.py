# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 4 - retraining (Option B).

For each repeat r = 1..N_REPEATS, each training set (unfiltered: IC_x0_1000_TTs; KOP-filtered: the
published set from step 3) and each of Models K-T (paper Table 2), with the settings that trained the published models:

  data      trajectories in ascending key order; one-step pairs (x_t -> x_t+1), 2,001 per
            trajectory, concatenated
  split     the first round(0.8 * pairs) pairs train, the rest are validation data
  model     Dense(w1, a1, input_dim=3) -> Dense(w2, a2) -> Dense(3, linear); loss MSE;
            optimiser and learning rate from Table 2
  fit       365 epochs, batch 32, validation_data = held-out pairs (reported, not used),
            EarlyStopping(monitor='loss', patience=5): training loss, final weights kept

Repeat r of model k is seeded with TRAIN_SEED + 100 r + k (the same seed for both sets).
The original training was not seeded, so no repeat reproduces the archived weights; the repeats
measure how much a model's Table 5 entry moves from one training run to the next.

Saved as models/retrained_r<r>/<set>/Model<L>.keras, with history and a result file.
All models train side by side (one process per model, one thread each); finished models are
skipped on restart.

    python code/04_train_models.py --repeats 5 --workers 24 --threads 1
"""

import json
import multiprocessing as mp
import os
import time
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np

import common
import config as C


def prepare_training_data(trajectories):
    """trajectories: (n, 2002, 3) in ascending key order -> nn_input, nn_output (n * 2001, 3)."""
    n, steps, _ = trajectories.shape
    nn_input = trajectories[:, :-1, :].reshape(n * (steps - 1), 3)
    nn_output = trajectories[:, 1:, :].reshape(n * (steps - 1), 3)
    return np.ascontiguousarray(nn_input), np.ascontiguousarray(nn_output)


def train_val_split(_input, _output):
    """As in the original training: round(), not int()."""
    k = round(len(_input) * C.TRAIN_FRACTION)
    return _input[:k], _output[:k], _input[k:], _output[k:]


def train_one(job):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(job["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from tensorflow.keras import optimizers
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.models import Sequential

    tf.keras.utils.set_random_seed(job["seed"])
    traj = np.load(C.DATA / f"{C.SETS[job['set']]['trajectories']}.npy")[:C.N_TRAIN]
    x_tr, y_tr, x_val, y_val = train_val_split(*prepare_training_data(traj))

    w1, w2, a1, a2, lr, opt = job["config"]
    optimizer_map = {"adam": optimizers.Adam, "nadam": optimizers.Nadam, "adamax": optimizers.Adamax,
                     "sgd": optimizers.SGD, "adadelta": optimizers.Adadelta, "rmsprop": optimizers.RMSprop}
    model = Sequential()
    model.add(Dense(w1, input_dim=3, activation=a1))
    model.add(Dense(w2, activation=a2))
    model.add(Dense(3, activation="linear"))
    model.compile(loss="mse", optimizer=optimizer_map[opt](learning_rate=lr))
    callbacks = [EarlyStopping(monitor=C.EARLY_STOPPING_MONITOR, patience=C.PATIENCE, verbose=1,
                               restore_best_weights=C.RESTORE_BEST_WEIGHTS)]

    tic = time.time()
    history = model.fit(x_tr, y_tr, epochs=job["epochs"], verbose=2, batch_size=C.BATCH_SIZE,
                        validation_data=(x_val, y_val), callbacks=callbacks)
    minutes = (time.time() - tic) / 60
    path = C.model_file(job["run"], job["set"], job["letter"])
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))

    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    result = {"run": job["run"], "set": job["set"], "model": f"Model{job['letter']}",
              "config": list(job["config"]), "seed": job["seed"], "epochs_run": len(h["loss"]),
              "stopped_early": len(h["loss"]) < job["epochs"],
              "final_training_loss": h["loss"][-1], "final_validation_loss": h["val_loss"][-1],
              "minutes": minutes, "train_pairs": int(len(x_tr)), "validation_pairs": int(len(x_val)),
              "environment": common.environment()}
    with open(str(path).replace(".keras", "_history.json"), "w") as f:
        json.dump(h, f)
    with open(str(path).replace(".keras", "_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("--repeats", type=int, default=C.N_REPEATS)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--threads", type=int, default=1, help="TensorFlow threads per model")
    p.add_argument("--epochs", type=int, default=C.EPOCHS, help="only change for a quick software test")
    a = p.parse_args()
    common.ensure_folders()
    if a.epochs != C.EPOCHS:
        common.log(f"  WARNING: {a.epochs} epochs, not the published {C.EPOCHS}; for testing only")
    for s in C.SETS:
        if not (C.DATA / f"{C.SETS[s]['trajectories']}.npy").exists():
            raise SystemExit(f"missing training data for '{s}': run steps 1-3 first")

    jobs = []
    for r, run in enumerate(C.retrained_runs(a.repeats), start=1):
        for s in C.SETS:
            for k, (letter, cfg) in enumerate(zip(C.MODEL_LETTERS, C.MODEL_CONFIGS)):
                path = C.model_file(run, s, letter)
                if path.exists() and os.path.exists(str(path).replace(".keras", "_result.json")):
                    continue
                jobs.append({"run": run, "set": s, "letter": letter, "config": cfg, "epochs": a.epochs,
                             "threads": a.threads, "seed": C.TRAIN_SEED + 100 * r + k})
    jobs.sort(key=lambda j: (-(j["config"][0] * j["config"][1]), j["run"]))      # largest first
    total = a.repeats * len(C.SETS) * len(C.MODEL_LETTERS)
    common.log(f"step 4: {len(jobs)} of {total} models to train ({total - len(jobs)} already done), "
               f"{min(a.workers, max(1, len(jobs)))} at a time, {a.threads} thread(s) each")

    if jobs:
        tic, done = time.time(), 0
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(train_one, jobs):
                done += 1
                common.log(f"  [{done}/{len(jobs)}] {r['run']} {r['set']:10s} {r['model']}: "
                           f"{r['epochs_run']} epochs, loss {r['final_training_loss']:.3e}, "
                           f"val {r['final_validation_loss']:.3e}; {r['minutes']:.0f} min; "
                           f"{(time.time() - tic) / 3600:.1f} h since start")

    import pandas as pd
    rows = []
    for run in C.retrained_runs(a.repeats):
        for s in C.SETS:
            for letter in C.MODEL_LETTERS:
                f = str(C.model_file(run, s, letter)).replace(".keras", "_result.json")
                if os.path.exists(f):
                    r = common.load_json(f)
                    rows.append({k: r[k] for k in ("run", "set", "model", "seed", "epochs_run", "stopped_early",
                                                   "final_training_loss", "final_validation_loss", "minutes")})
    pd.DataFrame(rows).to_csv(C.MODELS / "training_summary.csv", index=False)
    common.log(f"  {len(rows)}/{total} models trained -> models/training_summary.csv")


if __name__ == "__main__":
    main()
