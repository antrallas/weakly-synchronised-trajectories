# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 2 - trajectories.

Phase 1, for each initial condition x0:
    solve_ivp(lorenz, (0, T1 + dt), x0, args=(10, 8/3, 28), method='RK45',
              t_eval=np.arange(0, T1 + dt, dt))                    T1 = 5000, dt = 0.01
    keep the last state and add PERTURB = 10e-2 (= 0.1) to x          -> <stem>_LP_P.json
Phase 2, for each perturbed state:
    solve_ivp(lorenz, (0, T2 + dt), state, ..., method='RK45',
              t_eval=np.arange(0, T2 + dt, dt))                    T2 = 20: 2,002 states
                                                                       -> <stem>_TTs.json

The solver calls are exactly those that produced the paper's data. Work is checkpointed in
data/_parts (a restarted job carries on), and a .npy copy of each output is written next to
the JSON for the later steps (the JSON files are the published format and are kept).

    python code/02_generate_trajectories.py -i IC_x0_10000_baseline.json -p IC_x0_10000_LP_P -o IC_x0_10000_TTs -n 24
"""

import time
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from functools import partial
from multiprocessing import Pool

import numpy as np

import common
import config as C


def phase1(x0, t1_end):
    from scipy.integrate import solve_ivp
    t1 = np.arange(0, t1_end + C.DT, C.DT)
    sol = solve_ivp(common.lorenz, (0.0, t1_end + C.DT), x0, args=(C.SIGMA, C.BETA, C.RHO),
                    method="RK45", t_eval=t1)
    last = sol.y[:, -1]
    return [last[0] + C.PERTURB_X, last[1], last[2]]


def phase2(x0):
    from scipy.integrate import solve_ivp
    t2 = np.arange(0, C.T2 + C.DT, C.DT)
    sol = solve_ivp(common.lorenz, (0.0, C.T2 + C.DT), x0, args=(C.SIGMA, C.BETA, C.RHO),
                    method="RK45", t_eval=t2)
    return sol.y[:, :].T


def checkpointed_map(fn, items, tag, workers, chunk=500):
    """Map fn over items in order, saving each chunk of results to data/_parts."""
    parts = C.DATA / "_parts"
    parts.mkdir(exist_ok=True)
    out, tic = [], time.time()
    for s in range(0, len(items), chunk):
        f = parts / f"{tag}_{s:07d}.npy"
        if f.exists():
            out.append(np.load(f))
            continue
        with Pool(workers) as pool:
            res = pool.map(fn, items[s:s + chunk], chunksize=1)
        arr = np.asarray(res, dtype=np.float64)
        np.save(f, arr)
        out.append(arr)
        common.log(f"    {tag}: {min(s + chunk, len(items)):,}/{len(items):,} "
                   f"[{(time.time() - tic) / 60:.1f} min]")
    return np.concatenate(out)


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("-i", "--inputfile", default="IC_x0_10000_baseline.json")
    p.add_argument("-p", "--perturbedname", default="IC_x0_10000_LP_P", help="output stem, phase 1")
    p.add_argument("-o", "--outputname", default="IC_x0_10000_TTs", help="output stem, phase 2")
    p.add_argument("-n", "--num_processes", type=int, default=4)
    p.add_argument("--t1", type=float, default=C.T1,
                   help="transient length; only change this for a quick software test")
    a = p.parse_args()
    common.ensure_folders()
    if a.t1 != C.T1:
        common.log(f"  WARNING: T1 = {a.t1}, not the published {C.T1}; for testing only")

    lp_json, tt_json = C.DATA / f"{a.perturbedname}.json", C.DATA / f"{a.outputname}.json"
    if tt_json.exists() and (C.DATA / f"{a.outputname}.npy").exists():
        common.log(f"step 2: {tt_json.name} already exists - nothing to do")
        return

    x0s = np.asarray(common.load_json(C.DATA / a.inputfile)["ICs"])
    common.log(f"step 2: {len(x0s)} initial conditions from {a.inputfile}, {a.num_processes} processes")
    tag = a.outputname

    common.log(f"  phase 1: RK45 to T1 = {a.t1:g}, then x += {C.PERTURB_X:g}")
    lp = checkpointed_map(partial(phase1, t1_end=a.t1), list(x0s), f"{tag}_phase1", a.num_processes)
    common.save_json({"perturbedICs": lp}, lp_json)
    np.save(C.DATA / f"{a.perturbedname}.npy", lp)
    common.log(f"  phase 1 written: {lp_json.name} {lp.shape}")

    common.log(f"  phase 2: RK45 for T2 = {C.T2}, {len(np.arange(0, C.T2 + C.DT, C.DT))} states")
    lp = np.asarray(common.load_json(lp_json)["perturbedICs"])   # read back from the JSON, as in the original run
    tt = checkpointed_map(phase2, list(lp), f"{tag}_phase2", a.num_processes)
    np.save(C.DATA / f"{a.outputname}.npy", tt)
    common.save_json({str(i): tt[i] for i in range(len(tt))}, tt_json)
    common.log(f"  phase 2 written: {tt_json.name} {tt.shape}")
    common.save_json({"script": "02_generate_trajectories.py", "args": vars(a),
                      "environment": common.environment()},
                     C.DATA / f"{a.outputname}_provenance.json", indent=2)


if __name__ == "__main__":
    main()
