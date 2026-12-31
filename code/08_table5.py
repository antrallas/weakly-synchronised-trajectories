# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
"""
Step 8 - Table 5 and checks.                  (no public script: Table 5 was assembled by hand)

Option A (archived models): the replicated mean and SD of the prediction horizon next to the
published Table 5, value by value. A value is reproduced if it rounds to the published value.

Option B (retrained models, N repeats): for each model and set, the mean and SD across repeats
of the Table 5 entry, whether the published value lies within the range of the repeats, and in
how many repeats KOP filtering improved the mean prediction horizon.

The percentage columns are computed as in the paper:
    mean PH change (%) = (KOP mean - unfiltered mean) / unfiltered mean * 100
    SD reduction (%)   = (unfiltered SD - KOP SD) / unfiltered SD * 100

Data checks: the regenerated data against the archived files, the published KOP set (step 3),
Table 2 against the archived tuning result, and the batched prediction against the original loop.

Writes results/Table5_optionA.csv, Table5_optionB.csv, data_checks.csv, Table5_summary.txt,
Table5_report.tex (compiled to PDF if pdflatex is available) and checksums.txt. Builds whatever
is available: Option A alone, or A and B.

    python code/08_table5.py
"""

import shutil
import subprocess
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter

import numpy as np
import pandas as pd

import common
import config as C


def pct_change(new, old):
    return (new - old) / old * 100.0


def sd_reduction(old_sd, new_sd):
    return (old_sd - new_sd) / old_sd * 100.0


def tex(s):
    return (str(s).replace("\\", "/").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


# ---------------------------------------------------------------------------------------- checks
def data_checks():
    checks = []

    def add(name, result, detail):
        checks.append({"check": name, "result": result, "detail": detail})

    def same(a, b):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if a.shape != b.shape:
            return "FAIL", f"shapes differ: {a.shape} vs {b.shape}"
        if np.array_equal(a, b):
            return "PASS", "bit for bit"
        return "FAIL", f"largest difference {np.max(np.abs(a - b)):.2e}"

    arch = C.ARCHIVE / "data"
    for n in (C.N_TRAIN, C.N_POOL):
        regen = common.load_json(C.DATA / f"IC_x0_{n}_baseline.json")["ICs"]
        f = arch / f"IC_x0_{n}.json"
        if f.exists():
            add(f"regenerated initial conditions = archived IC_x0_{n}.json", *same(regen, common.load_json(f)["ICs"]))
        f = arch / f"IC_x0_{n}_LP_P.json"
        if f.exists():
            add(f"regenerated starts = archived IC_x0_{n}_LP_P.json",
                *same(np.load(C.DATA / f"IC_x0_{n}_LP_P.npy"), common.load_json(f)["perturbedICs"]))
    f = arch / f"IC_x0_{C.N_TRAIN}_TTs.json"
    tt = np.load(C.DATA / f"IC_x0_{C.N_TRAIN}_TTs.npy")
    if f.exists():
        d = common.load_json(f)
        add(f"regenerated unfiltered training set = archived {f.name}",
            *same(tt, [d[k] for k in sorted(d, key=int)]))
    pool = np.load(C.DATA / f"IC_x0_{C.N_POOL}_TTs.npy", mmap_mode="r")
    add("unfiltered training set = first 1,000 of the 10,000 (same seed)", *same(tt, pool[:C.N_TRAIN]))

    rep = C.RESULTS / "kop_set" / "published_kop_set_check.json"
    if rep.exists():
        r = common.load_json(rep)
        ok = r["starts_matched_exactly"] == C.N_TRAIN and r["distinct_keys"] == C.N_TRAIN
        add("published KOP set: every start is a row of the regenerated pool", "PASS" if ok else "FAIL",
            f"{r['starts_matched_exactly']} exact matches, {r['distinct_keys']} distinct keys")
        if r.get("training_file"):
            add("published KOP set = the file the KOP models were trained on",
                "PASS" if r["training_file_bit_identical"] else "FAIL",
                "bit for bit" if r["training_file_bit_identical"]
                else f"largest difference {r['training_file_max_difference']}")
        add(f"published KOP set: R(t) < {C.KOP_THRESHOLD} at every time (published calculation)",
            "PASS" if r["below_threshold_at_every_time"] else "FAIL", f"max R = {r['kop_max']:.5f}")

    f = C.ARCHIVE / "config" / "top10_1000TT_MSE.json"
    if f.exists():
        arch_cfg = common.load_json(f)["models"]
        bad = []
        for letter, mine, theirs in zip(C.MODEL_LETTERS, C.MODEL_CONFIGS, arch_cfg):
            ok = (int(float(mine[0])) == int(float(theirs[0])) and int(float(mine[1])) == int(float(theirs[1]))
                  and mine[2] == theirs[2] and mine[3] == theirs[3]
                  and abs(float(mine[4]) - float(theirs[4])) < 1e-12 and mine[5] == theirs[5])
            if not ok:
                bad.append(f"{letter}: {list(mine)} vs {list(theirs)}")
        add("Table 2 (config.py) = archived top10_1000TT_MSE.json", "PASS" if not bad else "FAIL",
            f"{len(arch_cfg)} configurations" + ("" if not bad else "; " + "; ".join(bad)))

    for s in C.SETS:
        f = C.PREDICTIONS / C.ARCHIVED_RUN / s / "batch_check.csv"
        bc = pd.read_csv(f) if f.exists() else None
        if bc is not None and len(bc) and int(bc["check_ics"].max()) > 0:
            worst_ph = float(bc["max_ph_difference_lt"].max())
            add(f"batched prediction = original one-start loop ({s})",
                "PASS" if worst_ph <= C.DT * C.LLE + 1e-9 else "FAIL",
                f"{int(bc['check_ics'].iloc[0])} starts x {len(bc)} models: largest PH difference "
                f"{worst_ph:.3f} LT; largest coordinate difference up to the PH "
                f"{float(bc['max_abs_difference_vs_original_loop'].max()):.1e}")
    return checks


# ---------------------------------------------------------------------------------------- option A
def option_a(ph):
    a = ph[ph.run == C.ARCHIVED_RUN]
    rows = []
    for letter in C.MODEL_LETTERS:
        u = a[(a.set == "unfiltered") & (a.model == f"Model{letter}")]
        k = a[(a.set == "kop") & (a.model == f"Model{letter}")]
        if u.empty or k.empty:
            continue
        pu, psu, pk, psk = C.TABLE5[letter]
        r = {"model": letter, "pub_unf_mean": pu, "A_unf_mean": u.mean_ph.iloc[0],
             "pub_unf_sd": psu, "A_unf_sd": u.std_ph.iloc[0],
             "pub_kop_mean": pk, "A_kop_mean": k.mean_ph.iloc[0],
             "pub_kop_sd": psk, "A_kop_sd": k.std_ph.iloc[0],
             "A_unf_never": int(u.n_never_reached.iloc[0]), "A_kop_never": int(k.n_never_reached.iloc[0])}
        pairs = [("unf_mean", pu), ("unf_sd", psu), ("kop_mean", pk), ("kop_sd", psk)]
        r["values_reproduced"] = sum(round(float(r[f"A_{n}"]) + 1e-12, 2) == v for n, v in pairs)
        r["max_abs_difference"] = max(abs(float(r[f"A_{n}"]) - v) for n, v in pairs)
        r["pub_mean_change_pct"] = pct_change(pk, pu)
        r["A_mean_change_pct"] = pct_change(r["A_kop_mean"], r["A_unf_mean"])
        r["pub_sd_reduction_pct"] = sd_reduction(psu, psk)
        r["A_sd_reduction_pct"] = sd_reduction(r["A_unf_sd"], r["A_kop_sd"])
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- option B
def option_b(ph):
    b = ph[ph.run.str.startswith("retrained_r")]
    if b.empty:
        return pd.DataFrame(), 0
    runs = sorted(b.run.unique())
    rows = []
    for letter in C.MODEL_LETTERS:
        m = b[b.model == f"Model{letter}"]
        per = []
        for run in runs:
            u = m[(m.run == run) & (m.set == "unfiltered")]
            k = m[(m.run == run) & (m.set == "kop")]
            if len(u) and len(k):
                per.append((u.mean_ph.iloc[0], u.std_ph.iloc[0], k.mean_ph.iloc[0], k.std_ph.iloc[0]))
        if not per:
            continue
        per = np.asarray(per)
        chg = pct_change(per[:, 2], per[:, 0])
        pu, psu, pk, psk = C.TABLE5[letter]
        rows.append({"model": letter, "repeats": len(per),
                     "pub_unf_mean": pu, "B_unf_mean": per[:, 0].mean(), "B_unf_mean_sd": per[:, 0].std(ddof=1) if len(per) > 1 else np.nan,
                     "B_unf_mean_min": per[:, 0].min(), "B_unf_mean_max": per[:, 0].max(),
                     "pub_kop_mean": pk, "B_kop_mean": per[:, 2].mean(), "B_kop_mean_sd": per[:, 2].std(ddof=1) if len(per) > 1 else np.nan,
                     "B_kop_mean_min": per[:, 2].min(), "B_kop_mean_max": per[:, 2].max(),
                     "pub_unf_sd": psu, "B_unf_sd": per[:, 1].mean(), "pub_kop_sd": psk, "B_kop_sd": per[:, 3].mean(),
                     "pub_mean_change_pct": pct_change(pk, pu), "B_mean_change_pct": chg.mean(),
                     "B_mean_change_pct_sd": chg.std(ddof=1) if len(chg) > 1 else np.nan,
                     "B_repeats_improved": int((chg > 0).sum()),
                     "pub_unf_within_range": bool(per[:, 0].min() - 0.005 <= pu <= per[:, 0].max() + 0.005),
                     "pub_kop_within_range": bool(per[:, 2].min() - 0.005 <= pk <= per[:, 2].max() + 0.005)})
    return pd.DataFrame(rows), len(runs)


# ---------------------------------------------------------------------------------------- main
def main():
    p = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter, description=__doc__.split("\n")[1])
    p.add_argument("--no_checksums", action="store_true", help="skip hashing the (large) data files")
    a = p.parse_args()
    ph = pd.read_csv(C.RESULTS / "ph_summary.csv")
    checks = data_checks()
    pd.DataFrame(checks).to_csv(C.RESULTS / "data_checks.csv", index=False)
    ta = option_a(ph)
    tb, n_rep = option_b(ph)
    if len(ta):
        ta.to_csv(C.RESULTS / "Table5_optionA.csv", index=False)
    if len(tb):
        tb.to_csv(C.RESULTS / "Table5_optionB.csv", index=False)
    pub_up = [m for m in C.MODEL_LETTERS if C.TABLE5[m][2] > C.TABLE5[m][0]]

    # ------------------------------------------------------------------ text summary
    L = ["Replication of Table 5, KOP paper (CNSNS 162, 110332)", "=" * 64, "", "Data checks"]
    L += [f"  {c['result']}  {c['check']}: {c['detail']}" for c in checks]
    sumA, sumB = [], []
    if len(ta):
        n_vals, n_ok = 4 * len(ta), int(ta.values_reproduced.sum())
        a_up = [r.model for r in ta.itertuples() if r.A_mean_change_pct > 0]
        sumA = [f"{n_ok}/{n_vals} published values reproduced to two decimals; largest difference "
                f"{ta.max_abs_difference.max():.4f} LT.",
                f"Models improved by KOP filtering: published {len(pub_up)} ({', '.join(pub_up)}); "
                f"archived models rerun {len(a_up)} ({', '.join(a_up) or 'none'})."]
        L += ["", "Option A - archived models (published -> rerun)",
              f"{'Model':6s} {'unf mean':>15s} {'unf SD':>15s} {'KOP mean':>15s} {'KOP SD':>15s}  reproduced"]
        for r in ta.itertuples():
            L.append(f"{r.model:6s} {r.pub_unf_mean:6.2f} -> {r.A_unf_mean:5.3f} {r.pub_unf_sd:6.2f} -> {r.A_unf_sd:5.3f}"
                     f" {r.pub_kop_mean:6.2f} -> {r.A_kop_mean:5.3f} {r.pub_kop_sd:6.2f} -> {r.A_kop_sd:5.3f}"
                     f"  {r.values_reproduced}/4")
        L += ["  " + s for s in sumA]
    if len(tb):
        b_up = [r.model for r in tb.itertuples() if r.B_repeats_improved > r.repeats / 2]
        within = int(tb.pub_unf_within_range.sum() + tb.pub_kop_within_range.sum())
        agree = sum((r.B_repeats_improved > r.repeats / 2) == (r.model in pub_up) for r in tb.itertuples())
        sumB = [f"{n_rep} retraining repeats per model and set.",
                f"Published mean within the range of the repeats: {within}/{2 * len(tb)} values.",
                f"Models improved by KOP filtering in most repeats: {len(b_up)} ({', '.join(b_up) or 'none'}); "
                f"published {len(pub_up)} ({', '.join(pub_up)}). Same verdict for {agree}/{len(tb)} models.",
                f"Average mean-PH change across models: published {tb.pub_mean_change_pct.mean():+.1f}%, "
                f"retrained {tb.B_mean_change_pct.mean():+.1f}%."]
        L += ["", f"Option B - retrained models, {n_rep} repeats (mean +/- SD across repeats)",
              f"{'Model':6s} {'unf mean: pub':>14s} {'retrained':>14s} {'KOP mean: pub':>14s} {'retrained':>14s}"
              f" {'change %: pub':>14s} {'retrained':>14s}  improved"]
        for r in tb.itertuples():
            L.append(f"{r.model:6s} {r.pub_unf_mean:14.2f} {r.B_unf_mean:7.2f} +/- {r.B_unf_mean_sd:4.2f}"
                     f" {r.pub_kop_mean:14.2f} {r.B_kop_mean:7.2f} +/- {r.B_kop_mean_sd:4.2f}"
                     f" {r.pub_mean_change_pct:14.1f} {r.B_mean_change_pct:7.1f} +/- {r.B_mean_change_pct_sd:4.1f}"
                     f"  {r.B_repeats_improved}/{r.repeats}")
        L += ["  " + s for s in sumB]
    (C.RESULTS / "Table5_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ------------------------------------------------------------------ LaTeX
    parts = [r"\documentclass[11pt]{article}",
             r"\usepackage[margin=2cm]{geometry}\usepackage{booktabs}\usepackage[T1]{fontenc}",
             r"\begin{document}",
             r"\section*{Replication of Table 5: Miller, Bartlett \& Antonopoulos, CNSNS 162 (2026) 110332}",
             r"Data regenerated from the published seeds (seed 42; transient 5000 time units); the published "
             r"KOP-filtered set identified in the regenerated pool from its saved starting states; prediction "
             r"from each set's own training starts $+10^{-4}$; prediction horizon: first $E\ge0.4$, in Lyapunov times."]
    if len(ta):
        body = "\n".join(
            f"{r.model} & {r.pub_unf_mean:.2f} & {r.A_unf_mean:.3f} & {r.pub_unf_sd:.2f} & {r.A_unf_sd:.3f} & "
            f"{r.pub_kop_mean:.2f} & {r.A_kop_mean:.3f} & {r.pub_kop_sd:.2f} & {r.A_kop_sd:.3f} & {r.values_reproduced}/4\\\\"
            for r in ta.itertuples())
        tabA = "\n".join([
            r"\begin{table}[ht]\centering\small",
            r"\caption{Option A: the 20 archived models rerun (Rerun) against Table 5 (Pub.).}",
            r"\begin{tabular}{l rrrr rrrr c}\toprule",
            r" & \multicolumn{4}{c}{Unfiltered} & \multicolumn{4}{c}{KOP-filtered} & \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r"Model & Mean & Rerun & SD & Rerun & Mean & Rerun & SD & Rerun & Reproduced\\\midrule",
            body, r"\bottomrule\end{tabular}\end{table}"])
        (C.RESULTS / "Table5_optionA.tex").write_text(tabA + "\n")
        parts += [r"\subsection*{Option A: archived models}", tabA,
                  r"\begin{itemize}" + "".join(rf"\item {tex(s)}" for s in sumA) + r"\end{itemize}"]
    if len(tb):
        body = "\n".join(
            f"{r.model} & {r.pub_unf_mean:.2f} & ${r.B_unf_mean:.2f}\\pm{r.B_unf_mean_sd:.2f}$ & "
            f"{r.pub_kop_mean:.2f} & ${r.B_kop_mean:.2f}\\pm{r.B_kop_mean_sd:.2f}$ & "
            f"${r.pub_mean_change_pct:+.1f}$ & ${r.B_mean_change_pct:+.1f}\\pm{r.B_mean_change_pct_sd:.1f}$ & "
            f"{r.B_repeats_improved}/{r.repeats}\\\\" for r in tb.itertuples())
        tabB = "\n".join([
            r"\begin{table}[ht]\centering\small",
            rf"\caption{{Option B: Models K--T retrained {n_rep} times on the same two training sets "
            r"(mean $\pm$ SD across repeats) against Table 5 (Pub.).}",
            r"\begin{tabular}{l rr rr rr c}\toprule",
            r" & \multicolumn{2}{c}{Unfiltered mean} & \multicolumn{2}{c}{KOP-filtered mean} & "
            r"\multicolumn{2}{c}{Mean PH change (\%)} & KOP better\\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"Model & Pub. & Retrained & Pub. & Retrained & Pub. & Retrained & (repeats)\\\midrule",
            body, r"\bottomrule\end{tabular}\end{table}"])
        (C.RESULTS / "Table5_optionB.tex").write_text(tabB + "\n")
        parts += [r"\subsection*{Option B: retrained models}", tabB,
                  r"\begin{itemize}" + "".join(rf"\item {tex(s)}" for s in sumB) + r"\end{itemize}"]
    rows = "\n".join(f"{tex(c['check'])} & {c['result']} & {tex(c['detail'])}\\\\" for c in checks)
    parts += [r"\subsection*{Data checks}",
              r"\begin{tabular}{p{7.2cm}lp{7.2cm}}\toprule Check & Result & Detail\\\midrule",
              rows, r"\bottomrule\end{tabular}"]
    env = common.environment()
    parts += [rf"\par\medskip\noindent\small Environment: Python {tex(env.get('python'))}, NumPy {tex(env.get('numpy'))}, "
              rf"SciPy {tex(env.get('scipy', '?'))}; host {tex(env.get('host'))}.", r"\end{document}"]
    (C.RESULTS / "Table5_report.tex").write_text("\n".join(parts) + "\n")
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "Table5_report.tex"], cwd=str(C.RESULTS),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for ext in (".aux", ".log"):
            f = C.RESULTS / f"Table5_report{ext}"
            if f.exists():
                f.unlink()

    if not a.no_checksums:
        lines = [f"{common.sha256(f)}  {f.relative_to(C.ROOT)}"
                 for f in sorted(C.DATA.glob("*")) if f.is_file() and f.suffix in (".json", ".npy")]
        (C.RESULTS / "checksums.txt").write_text("\n".join(lines) + "\n")
    common.log("step 8: written results/Table5_summary.txt, Table5_option*.csv/.tex, Table5_report.tex, "
               "data_checks.csv" + ("" if a.no_checksums else ", checksums.txt"))


if __name__ == "__main__":
    main()
