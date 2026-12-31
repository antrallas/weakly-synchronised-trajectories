# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 1 - initial conditions.

    np.random.seed(seed); x0s = 30 * (np.random.random((number, 3)) - 0.5)

i.e. uniform in [-15, 15)^3. Written to data/IC_x0_<number>_<datasetName>.json as {"ICs": [...]}.
Table 5 needs seed 42 ("baseline") twice: 10,000 starts (the KOP selection pool) and
1,000 starts (the unfiltered training set). With the same seed the 1,000 are the first
1,000 of the 10,000; step 8 checks this.

    python code/01_generate_ics.py -n 10000 -s 42 -d baseline
    python code/01_generate_ics.py -n 1000  -s 42 -d baseline
"""

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np

import common
import config as C


def generate_initial_conditions(number, seed):
    np.random.seed(seed)
    return 30 * (np.random.random((number, 3)) - 0.5)


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("-n", "--number", type=int, default=C.N_POOL)
    p.add_argument("-s", "--seed", type=int, default=C.SEED_BASELINE)
    p.add_argument("-d", "--datasetName", type=str, default="baseline")
    a = p.parse_args()
    common.ensure_folders()
    out = C.DATA / f"IC_x0_{a.number}_{a.datasetName}.json"
    x0s = generate_initial_conditions(a.number, a.seed)
    common.save_json({"ICs": x0s}, out, indent=2)
    common.log(f"step 1: {a.number} initial conditions, seed {a.seed} -> {out.name}")
    common.log(f"        first: {x0s[0].tolist()}")


if __name__ == "__main__":
    main()
