# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 3 - the published KOP-filtered set.

The draw that produced the published KOP set (10 May 2025) was not seeded, so it cannot be drawn
again. Its 1,000 trajectories are identified instead: each starts exactly at one row of the
regenerated pool's starting states (IC_x0_10000_LP_P), so the starting states saved by that draw
(archive/data/selected_trajectories_iter10_ics.json) give the keys without ambiguity.

Then:
  - the set is taken from the regenerated pool, in ascending key order (the order the published
    models were trained in: keys sorted as integers);
  - it is compared with the file the KOP-filtered models were trained on
    (archive/data/selected_trajectories_iter10_1000_TTs.json);
  - its KOP R(t) is recomputed with the published calculation (the Hilbert transform across the
    1,000 trajectories at each time, as in the code that selected it) and checked
    against R < 0.053.

Writes data/IC_x0_1000_KOP_TTs.npy (training set, Option B), data/IC_x0_1000_KOP_LP_P.npy
(starts for prediction), data/published_KOP_keys.json, and results/kop_set/ (check, plot).

    python code/03_published_kop_set.py
"""

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np
import scipy.signal

import common
import config as C


def compute_kuramoto_order_parameter(X_values):
    """As in the code that selected the published set: the Hilbert transform of each time column (across trajectories)."""
    num_trajectories, num_time_steps = X_values.shape
    KOP_values = np.zeros(num_time_steps)
    for t in range(num_time_steps):
        x_t = X_values[:, t]
        analytic_signal = scipy.signal.hilbert(x_t)
        phase_angles = np.angle(analytic_signal)
        order_parameter = np.mean(np.exp(1j * phase_angles))
        KOP_values[t] = np.abs(order_parameter)
    return KOP_values


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("--starts", default=str(C.ARCHIVE / "data" / C.PUBLISHED_KOP_STARTS))
    p.add_argument("--training_file", default=str(C.ARCHIVE / "data" / C.PUBLISHED_KOP_TRAINING_FILE),
                   help="the file the archived KOP models were trained on (checked if present)")
    a = p.parse_args()
    common.ensure_folders()
    out = C.RESULTS / "kop_set"
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    lp = np.load(C.DATA / f"IC_x0_{C.N_POOL}_LP_P.npy")
    pool = np.load(C.DATA / f"IC_x0_{C.N_POOL}_TTs.npy", mmap_mode="r")
    ics = np.asarray(common.load_json(a.starts)["perturbedICs"], dtype=np.float64)
    common.log(f"step 3: published KOP set: {len(ics)} starting states from {a.starts}")

    index = {tuple(row): i for i, row in enumerate(lp)}
    keys = [index.get(tuple(row)) for row in ics]
    n_found = sum(k is not None for k in keys)
    n_distinct = len(set(k for k in keys if k is not None))
    report["starts_matched_exactly"] = n_found
    report["distinct_keys"] = n_distinct
    common.log(f"  exact matches in the regenerated pool: {n_found}/{len(ics)}, distinct: {n_distinct}")
    if n_found != len(ics) or n_distinct != len(ics):
        raise SystemExit("  the published set is not made of pool trajectories - stopping")
    keys = sorted(keys)
    report["keys_in_file_order"] = bool(keys == [index[tuple(r)] for r in ics])

    kop = np.asarray(pool[keys], dtype=np.float64)
    common.save_npy(C.DATA / f"{C.SETS['kop']['trajectories']}.npy", kop)
    common.save_npy(C.DATA / f"{C.SETS['kop']['starts']}.npy", kop[:, 0, :])
    common.save_json({"keys": keys, "source": a.starts, "pool": f"IC_x0_{C.N_POOL}_TTs",
                      "description": "keys (row numbers in the seed-42 pool of 10,000) of the published "
                                     "KOP-filtered training set, in training order"},
                     C.DATA / "published_KOP_keys.json", indent=1)
    starts_equal = bool(np.array_equal(kop[:, 0, :], ics[np.argsort([index[tuple(r)] for r in ics])]))
    report["starts_bit_identical"] = starts_equal

    # the file the archived KOP models were trained on, keys sorted as integers (as in the original training)
    try:
        tt = common.load_json(a.training_file)
        tkeys = sorted(tt.keys(), key=lambda k: int(k))
        arch = np.asarray([tt[k] for k in tkeys], dtype=np.float64)
        same = bool(arch.shape == kop.shape and np.array_equal(arch, kop))
        report["training_file"] = a.training_file
        report["training_file_bit_identical"] = same
        report["training_file_max_difference"] = (float(np.max(np.abs(arch - kop)))
                                                  if arch.shape == kop.shape else None)
        report["training_file_keys_are_pool_keys"] = bool([int(k) for k in tkeys] == keys)
        common.log(f"  training file of the archived models: {'bit for bit identical' if same else 'DIFFERS'}"
                   f" (largest difference {report['training_file_max_difference']}); "
                   f"its keys are the pool keys: {report['training_file_keys_are_pool_keys']}")
    except FileNotFoundError:
        report["training_file"] = None
        common.log(f"  training file {a.training_file} not present - comparison skipped")

    R = compute_kuramoto_order_parameter(kop[:, :, 0])
    report.update({"kop_max": float(R.max()), "kop_mean": float(R.mean()),
                   "below_threshold_at_every_time": bool(np.all(R < C.KOP_THRESHOLD)),
                   "threshold": C.KOP_THRESHOLD})
    common.save_json(report, out / "published_kop_set_check.json", indent=2)
    np.save(out / "kop_values.npy", R)
    common.log(f"  KOP (published calculation): max {R.max():.5f}, mean {R.mean():.5f}; "
               f"below {C.KOP_THRESHOLD} at every time: {report['below_threshold_at_every_time']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(0, C.T2 + C.DT, C.DT)[:len(R)]
    plt.figure(figsize=(10, 5))
    plt.plot(t, R, color="blue", linewidth=1.0, label="KOP of the published set")
    plt.axhline(C.KOP_THRESHOLD, color="red", linestyle="--", label=f"Threshold = {C.KOP_THRESHOLD}")
    plt.xlabel("Time")
    plt.ylabel("Kuramoto order parameter (published calculation)")
    plt.title(f"Published KOP-filtered set: max R = {R.max():.4f}")
    plt.ylim(0, max(0.1, 1.2 * R.max()))
    plt.legend()
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out / "kop_published_set.png", dpi=150)
    plt.close()
    common.log(f"  written: data/{C.SETS['kop']['trajectories']}.npy, {C.SETS['kop']['starts']}.npy, "
               f"published_KOP_keys.json; results/kop_set/")


if __name__ == "__main__":
    main()
