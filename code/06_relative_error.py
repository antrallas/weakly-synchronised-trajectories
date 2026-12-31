# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 6 - relative error.

For every start and time point:  E(t) = ||x_true(t) - x_pred(t)|| / ||x_true(t)||
(time in Lyapunov times: t * 0.9036).

Tidied: the public step-5 script looks for files named with the start's coordinates, which
the public step 4a never writes. Here starts are matched by their index, which is how step 5
stores the ground truth and the predictions. Every run found in predictions/ is processed;
files already up to date are skipped.

Output: predictions/<run>/<set>/Model<L>_relerr.npy (starts x 2,002).

    python code/06_relative_error.py
"""

import os
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np

import common
import config as C


def compute_relative_error(ground_truth, predicted):
    if ground_truth.shape != predicted.shape:
        raise ValueError(f"shapes differ: ground truth {ground_truth.shape}, predicted {predicted.shape}")
    return np.linalg.norm(ground_truth - predicted, axis=-1) / np.linalg.norm(ground_truth, axis=-1)


def main():
    ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1]).parse_args()
    runs = sorted(d.name for d in C.PREDICTIONS.iterdir() if d.is_dir() and d.name != "groundtruth")
    gts = {s: np.load(C.PREDICTIONS / "groundtruth" / f"{s}.npy") for s in C.SETS}
    for run in runs:
        n = 0
        for s in C.SETS:
            d = C.PREDICTIONS / run / s
            for letter in C.MODEL_LETTERS:
                pf, ef = d / f"Model{letter}_predicted.npy", d / f"Model{letter}_relerr.npy"
                if not pf.exists():
                    continue
                if ef.exists() and os.path.getmtime(ef) >= os.path.getmtime(pf):
                    n += 1
                    continue
                common.save_npy(ef, compute_relative_error(gts[s], np.load(pf)))
                n += 1
        common.log(f"step 6: {run}: relative errors for {n} models")


if __name__ == "__main__":
    main()
