# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 5 - prediction.

Each model predicts from the starts of its own training set (Table 5): the first state of each
training trajectory with 1e-4 added to x, y and z (config.PRED_PERTURB). For each start:

  ground truth  solve_ivp(lorenz, (0, T + dt), start, method='RK45', t_eval=np.arange(0, T + dt, dt)),
                T = 20: 2,002 states (computed once per training set, shared by all models)
  prediction    the model applied recursively 2,001 times from the start

--runs archived   the 20 archived models (Option A)
--runs retrained  the retrained models from step 4 (Option B)

Tidied: the recursion runs for all 1,000 starts at once (one model call per step) instead of
one model.predict() call per start per step. Each row of a dense network is computed on its own,
so this changes only round-off. The script checks it: for the first --check_ics starts of every
archived model it also runs the original one-start loop and records the largest difference and
the difference in prediction horizon (predictions/archived/<set>/batch_check.csv).

Output: predictions/<run>/<set>/Model<L>_predicted.npy; predictions/groundtruth/<set>.npy.

    python code/05_predict.py --runs archived --workers 20
    python code/05_predict.py --runs retrained --workers 24
"""

import multiprocessing as mp
import os
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np

import common
import config as C


def starts_for(set_name):
    lp = np.load(C.DATA / f"{C.SETS[set_name]['starts']}.npy")[:C.N_TRAIN]
    return lp + C.PRED_PERTURB                       # added to all three components, as in the original run


def ground_truth_one(x0):
    from scipy.integrate import solve_ivp
    t = np.arange(0, C.T_PRED + C.DT, C.DT)
    sol = solve_ivp(common.lorenz, (0.0, C.T_PRED + C.DT), x0, args=(C.SIGMA, C.BETA, C.RHO),
                    method="RK45", t_eval=t)
    return sol.y[:, :].T


def ph_index(pred, truth):
    e = np.linalg.norm(truth - pred, axis=-1) / np.linalg.norm(truth, axis=-1)
    hit = np.nonzero(e >= C.ERROR_THRESHOLD - 1e-10)[0]
    return int(hit[0]) if len(hit) else len(e) - 1


def load_model_any(path):
    """Load a .keras model whatever its internal format.

    TensorFlow 2.12 (the version that produced the paper) can write HDF5 data into a file named
    .keras. Keras 3 (TensorFlow >= 2.16) only opens .keras files that are zip archives, so an HDF5
    file is loaded through a temporary copy named .h5. The weights are the same either way.
    """
    import shutil
    import tempfile
    import zipfile
    import tensorflow as tf
    if zipfile.is_zipfile(path):
        return tf.keras.models.load_model(path, compile=False)
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "model.h5")
        shutil.copyfile(path, tmp)
        return tf.keras.models.load_model(tmp, compile=False)


def predict_one(job):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(job["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = load_model_any(job["model_file"])
    starts = starts_for(job["set"])
    n_steps = len(np.arange(0, C.T_PRED + C.DT, C.DT)) - 1

    traj = np.zeros((len(starts), n_steps + 1, 3), dtype=np.float64)
    traj[:, 0] = starts
    state = starts
    for step in range(n_steps):
        state = model(state, training=False).numpy()
        traj[:, step + 1] = state
    common.save_npy(job["out"], traj)

    # the original loop (one start, one model.predict call per step), for comparison
    worst, worst_ph = 0.0, 0.0
    if job["check_ics"]:
        gt = np.load(C.PREDICTIONS / "groundtruth" / f"{job['set']}.npy")
        t_lyap = np.arange(0, C.T_PRED + C.DT, C.DT) * C.LLE
        for i in range(job["check_ics"]):
            one = np.zeros((n_steps + 1, 3))
            cur = np.expand_dims([starts[i]], axis=1)[0]       # shape (1, 3), as in the original loop
            one[0] = cur[0]
            for step in range(n_steps):
                nxt = model.predict(cur, verbose=0)
                one[step + 1] = nxt[0]
                cur = nxt
            k_one, k_bat = ph_index(one, gt[i]), ph_index(traj[i], gt[i])
            upto = max(k_one, k_bat) + 1
            worst = max(worst, float(np.max(np.abs(one[:upto] - traj[i, :upto]))))
            worst_ph = max(worst_ph, abs(float(t_lyap[k_one] - t_lyap[k_bat])))
    return {"run": job["run"], "set": job["set"], "model": job["model"], "check_ics": job["check_ics"],
            "max_abs_difference_vs_original_loop": worst, "max_ph_difference_lt": worst_ph}


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("--runs", choices=["archived", "retrained", "all"], default="all")
    p.add_argument("--repeats", type=int, default=C.N_REPEATS)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--check_ics", type=int, default=5,
                   help="starts per archived model also run with the original one-start loop")
    a = p.parse_args()
    common.ensure_folders()
    runs = ([C.ARCHIVED_RUN] if a.runs in ("archived", "all") else []) + \
           (C.retrained_runs(a.repeats) if a.runs in ("retrained", "all") else [])

    gt_dir = C.PREDICTIONS / "groundtruth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for s in C.SETS:
        gt_file = gt_dir / f"{s}.npy"
        if not gt_file.exists():
            starts = starts_for(s)
            common.log(f"step 5: {s}: ground truth for {len(starts)} starts (RK45, T = {C.T_PRED})")
            with mp.get_context("spawn").Pool(a.workers) as pool:
                gt = np.asarray(pool.map(ground_truth_one, list(starts), chunksize=10))
            common.save_npy(gt_file, gt)
            common.save_npy(gt_dir / f"{s}_starts.npy", starts)

    jobs, absent = [], 0
    for run in runs:
        for s in C.SETS:
            out = C.PREDICTIONS / run / s
            out.mkdir(parents=True, exist_ok=True)
            for letter in C.MODEL_LETTERS:
                mf, pf = C.model_file(run, s, letter), out / f"Model{letter}_predicted.npy"
                if pf.exists():
                    continue
                if not mf.exists():
                    absent += 1
                    continue
                jobs.append({"run": run, "set": s, "model": f"Model{letter}", "model_file": str(mf),
                             "out": str(pf), "threads": a.threads,
                             "check_ics": a.check_ics if run == C.ARCHIVED_RUN else 0})
    common.log(f"step 5: predicting with {len(jobs)} models ({absent} models not found, skipped)")

    checks = []
    if jobs:
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(predict_one, jobs):
                checks.append(r)
                extra = (f"; batched vs original loop: largest difference "
                         f"{r['max_abs_difference_vs_original_loop']:.1e}, PH difference "
                         f"{r['max_ph_difference_lt']:.3f} LT" if r["check_ics"] else "")
                common.log(f"  {r['run']} {r['set']:10s} {r['model']}: done{extra}")

    import pandas as pd
    for s in C.SETS:
        new = pd.DataFrame([c for c in checks if c["run"] == C.ARCHIVED_RUN and c["set"] == s])
        f = C.PREDICTIONS / C.ARCHIVED_RUN / s / "batch_check.csv"
        if len(new):
            if f.exists():
                new = pd.concat([pd.read_csv(f), new]).drop_duplicates("model", keep="last")
            new.sort_values("model").to_csv(f, index=False)


if __name__ == "__main__":
    main()
