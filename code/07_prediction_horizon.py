# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 7 - prediction horizons.

For each start, the prediction horizon (PH) is the first time, in Lyapunov times (t * 0.9036),
at which E >= 0.4 - 1e-10. Starts whose error never reaches 0.4 are left out (and counted).
Mean and standard deviation (population, ddof = 0) of PH per model are the Table 5 entries.

Writes results/<run>/<set>/all_prediction_horizons_Model<L>.csv and top10_..., three plots per
model for the archived models (as in the original analysis: PH per start with mean +/- SD, PDF with a
normal fit, PDF with several fits), and results/ph_summary.csv (every run, set and model).
Tidied: plots use matplotlib only (no seaborn).

    python code/07_prediction_horizon.py
"""

import warnings
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np
import pandas as pd
from scipy import stats

import common
import config as C


def find_prediction_horizons(relerr, t_lyap, threshold=C.ERROR_THRESHOLD):
    """PH per start (NaN where E never reaches the threshold)."""
    hit = relerr >= threshold - 1e-10
    first = hit.argmax(axis=1)
    ph = t_lyap[first].astype(float)
    ph[~hit.any(axis=1)] = np.nan
    return ph


def calculate_optimal_bins(data, method="fd"):
    data = np.asarray(data)
    n = len(data)
    if method == "fd":
        bin_width = 2 * stats.iqr(data) * n ** (-1 / 3)
    elif method == "scott":
        bin_width = 3.5 * np.std(data, ddof=1) * n ** (-1 / 3)
    else:
        return int(np.ceil(np.log2(n) + 1))
    if bin_width <= 0:
        return 10
    return max(1, int(np.ceil((data.max() - data.min()) / bin_width)))


def plots(ph, mean, sd, model, out, plt):
    warnings.filterwarnings("ignore", category=RuntimeWarning)     # distribution fits that do not converge
    x = np.arange(len(ph))
    plt.figure(figsize=(16, 10))
    plt.plot(x, ph, "o", markersize=4, alpha=0.6, label="Data points")
    plt.axhline(mean, color="r", linewidth=2, label=f"Mean: {mean:.2f}")
    plt.axhline(mean + sd, color="g", linestyle="--", linewidth=2, label=f"+1 SD: {mean + sd:.2f}")
    plt.axhline(mean - sd, color="g", linestyle="--", linewidth=2, label=f"-1 SD: {mean - sd:.2f}")
    plt.axhspan(mean - sd, mean + sd, color="green", alpha=0.1)
    plt.xlabel("Initial condition index")
    plt.ylabel("Prediction horizon (Lyapunov times)")
    plt.title(f"Prediction horizon per initial condition - {model}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out / f"prediction_horizons_mean_stddev_{model}.png", dpi=120)
    plt.close()

    nbins = calculate_optimal_bins(ph)
    bandwidth = len(ph) ** (-1 / 5) * sd
    plt.figure(figsize=(10, 7))
    plt.hist(ph, bins=nbins, density=True, color="lightblue", edgecolor="black", alpha=0.7)
    xs = np.linspace(0, ph.max() + 3 * bandwidth, 200)
    params = stats.norm.fit(ph)
    plt.plot(xs, stats.norm.pdf(xs, *params), color="#282828", linewidth=2, label="Normal fit")
    plt.axvline(mean, color="red", linestyle="--", linewidth=2, label=f"Mean: {mean:.3f}")
    band = (xs >= mean - sd) & (xs <= mean + sd)
    plt.fill_between(xs[band], stats.norm.pdf(xs[band], *params), color="red", alpha=0.3, label="+/-1 SD")
    plt.xlabel("Prediction horizon (Lyapunov times)")
    plt.ylabel("Probability density")
    plt.title(f"Probability density of prediction horizons - {model}")
    plt.legend()
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out / f"prediction_horizons_pdf_{model}.png", dpi=120)
    plt.close()

    plt.figure(figsize=(12, 8))
    plt.hist(ph, bins=nbins, density=True, color="lightgray", edgecolor="black", alpha=0.5, label="Histogram")
    for dist, name, color in [(stats.norm, "Normal", "blue"), (stats.lognorm, "Log-normal", "green"),
                              (stats.gamma, "Gamma", "orange"), (stats.beta, "Beta", "purple")]:
        try:
            prm = dist.fit(ph)
            plt.plot(xs, dist.pdf(xs, *prm), color=color, linewidth=2, label=name)
        except Exception as e:  # noqa: BLE001 - as in the original analysis, a failed fit is reported and skipped
            common.log(f"    could not fit {name}: {e}")
    plt.axvline(mean, color="red", linestyle="--", linewidth=2, label=f"Mean: {mean:.3f}")
    plt.xlabel("Prediction horizon (Lyapunov times)")
    plt.ylabel("Probability density")
    plt.title(f"Probability density with several fits - {model}")
    plt.legend()
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out / f"prediction_horizons_multi_fit_{model}.png", dpi=120)
    plt.close()


def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("--plots", choices=["archived", "all", "none"], default="archived",
                   help="which runs get the three plots per model")
    a = p.parse_args()
    t_lyap = np.arange(0, C.T_PRED + C.DT, C.DT) * C.LLE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = sorted(d.name for d in C.PREDICTIONS.iterdir() if d.is_dir() and d.name != "groundtruth")
    rows = []
    for run in runs:
        for s in C.SETS:
            out = C.RESULTS / run / s
            starts = np.load(C.PREDICTIONS / "groundtruth" / f"{s}_starts.npy")
            for letter in C.MODEL_LETTERS:
                model = f"Model{letter}"
                ef = C.PREDICTIONS / run / s / f"{model}_relerr.npy"
                if not ef.exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                ph_all = find_prediction_horizons(np.load(ef), t_lyap)
                keep = ~np.isnan(ph_all)
                ph = ph_all[keep]
                mean, sd = float(np.mean(ph)), float(np.std(ph, ddof=0))
                df = pd.DataFrame({"start_index": np.arange(len(ph_all))[keep], "PredictionHorizon": ph,
                                   "InitialCondition": [", ".join(f"{v:.6f}" for v in ic) for ic in starts[keep]]})
                df["Mean"], df["StdDev"], df["Model"], df["Perturbation"] = mean, sd, model, f"{C.PRED_PERTURB:.2e}"
                df = df.sort_values("PredictionHorizon", ascending=False)
                df.to_csv(out / f"all_prediction_horizons_{model}.csv", index=False)
                df.head(10).to_csv(out / f"top10_prediction_horizons_{model}.csv", index=False)
                rows.append({"run": run, "set": s, "model": model, "n_starts": int(len(ph_all)),
                             "n_with_ph": int(keep.sum()), "n_never_reached": int((~keep).sum()),
                             "mean_ph": mean, "std_ph": sd, "median_ph": float(np.median(ph)),
                             "min_ph": float(ph.min()), "max_ph": float(ph.max())})
                if a.plots == "all" or (a.plots == "archived" and run == C.ARCHIVED_RUN):
                    plots(ph, mean, sd, model, out, plt)
        n = sum(r["run"] == run for r in rows)
        common.log(f"step 7: {run}: prediction horizons for {n} models")
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit("step 7: no relative errors found - run steps 5 and 6 first")
    pd.DataFrame(rows).sort_values(["run", "set", "model"]).to_csv(C.RESULTS / "ph_summary.csv", index=False)
    common.log("  written: results/ph_summary.csv, results/<run>/<set>/")


if __name__ == "__main__":
    main()
