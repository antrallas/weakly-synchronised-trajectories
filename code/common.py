# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""Small helpers shared by the replication scripts (logging, JSON, the Lorenz equations)."""

import datetime
import hashlib
import json
import os
import platform
import sys

import numpy as np

import config as C


def log(msg=""):
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class NumpyArrayEncoder(json.JSONEncoder):
    """Numpy arrays are written as lists (the format of the original data files)."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)


def save_json(obj, path, indent=None):
    """Write JSON atomically (a half-written file is never left behind)."""
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, cls=NumpyArrayEncoder, indent=indent)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def lorenz(t, state, sigma, beta, rho):
    """Lorenz system, exactly as in the code that produced the paper's data."""
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def environment():
    """Versions of everything that can change the numbers."""
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "host": platform.node(), "numpy": np.__version__}
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except ImportError:
        pass
    if "tensorflow" in sys.modules:
        env["tensorflow"] = sys.modules["tensorflow"].__version__
    return env


def ensure_folders():
    for d in (C.ARCHIVE, C.DATA, C.MODELS, C.PREDICTIONS, C.RESULTS, C.LOGS):
        d.mkdir(parents=True, exist_ok=True)


def save_npy(path, arr):
    """np.save atomically (another job reading the file never sees half of it)."""
    path = str(path)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
