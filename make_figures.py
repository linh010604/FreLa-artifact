"""Figures 5-10 of the FreLa paper, drawn from result files (replaces the hard-coded
numbers in hjsa_diagram.py).

  fig5_noise_sweep       TPR@1%FPR and speech STOI vs. white-noise SNR
                         (eval_tables_v2.py --suite noise; table6.csv + table_quality.csv)
  fig6_ai_distortions    TPR@1%FPR after Demucs and FreeVC (eval_tables_v2.py --ai; table6.csv)
  fig7_hsj_score         HSJ: median detection score / tau vs. queries (per-query HSJ logs)
  fig8_hsj_snr           HSJ: median best SNR vs. queries
  fig9_attack_outcomes   HSJ: success rate, initialization failures, median best SNR
                         (*_summary.csv written by HJSA_spectrogram.py)
  fig10_linf_distortion  HSJ: median best L-inf distance vs. queries

Each figure is made only if its inputs are given and found; the others are skipped.

Usage:
  python make_figures.py --noise results_noise_final --ai results_ai \
      --hsj HSJ_shift --out paper_edits/latex/files
"""
import argparse
import glob
import os
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import rcParams  # noqa: E402

rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10, "axes.linewidth": 0.8, "axes.edgecolor": "#444444",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "grid.linestyle": "--",
    "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": True,
    "legend.framealpha": 0.9, "legend.edgecolor": "#CCCCCC", "legend.fontsize": 8,
    "figure.dpi": 150, "pdf.fonttype": 42,
})

# key in the result files -> (label, colour, line style, marker, hatch)
METHODS = {
    "frela_shift_B4": ("FreLa (ours)", "#2980b9", "-", "*", "xxxx"),
    "frela_shift": ("FreLa (ours)", "#2980b9", "-", "*", "xxxx"),
    "audioseal": ("AudioSeal", "#c0392b", "--", "^", "////"),
    "wavmark": ("WavMark", "#27ae60", "-.", "s", "...."),
    "timbre": ("Timbre", "#e07b39", ":", "D", "\\\\\\\\"),
    "silentcipher": ("SilentCipher", "#8e44ad", (0, (5, 1)), "v", "----"),
    "audiowmark": ("audiowmark", "#7f8c8d", (0, (3, 1, 1, 1)), "o", "||||"),
}
ORDER = list(METHODS)


def rd(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def methods_in(keys):
    keys = [k for k in ORDER if k in set(keys)]
    if "frela_shift_B4" in keys and "frela_shift" in keys:
        keys.remove("frela_shift")
    return keys


# ----------------------------------------------------------------------- fig 5
def fig_noise(folder, out):
    t6 = rd(Path(folder) / "table6.csv")
    t6 = t6[t6.attack.str.fullmatch(r"WN[\d.]+")].copy()
    if t6.empty:
        print("[fig5] no WN<snr> rows in", folder, "- run eval_tables_v2.py --suite noise")
        return
    t6["snr"] = t6.attack.str[2:].astype(float)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for m in methods_in(t6.method):
        lab, c, ls, mk, _ = METHODS[m]
        d = t6[t6.method == m].sort_values("snr")
        ax.plot(d.snr, d["TPR@1%FPR"], color=c, ls=ls, marker=mk, ms=4, lw=1.6, label=lab)
    ax.set_xlabel("SNR of added white noise (dB)")
    ax.set_ylabel("TPR @ 1% FPR")
    ax.set_ylim(-0.03, 1.05)
    ax.invert_xaxis()  # left: mild noise, right: strong noise
    qf = Path(folder) / "table_quality.csv"
    if qf.exists():
        q = rd(qf)
        q = q[(q.source == "clean") & q.attack.str.fullmatch(r"WN[\d.]+")].copy()
        if not q.empty:
            q["snr"] = q.attack.str[2:].astype(float)
            q = q.sort_values("snr")
            ax2 = ax.twinx()
            ax2.plot(q.snr, q.stoi, color="#555555", ls=(0, (1, 1)), lw=1.4, label="STOI (speech)")
            ax2.set_ylabel("STOI of noisy speech", color="#555555")
            ax2.set_ylim(0, 1.05)
            ax2.grid(False)
            ax2.spines["right"].set_visible(True)
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower left")
            save(fig, out, "fig5_noise_sweep")
            return
    ax.legend(loc="lower left")
    save(fig, out, "fig5_noise_sweep")


# ----------------------------------------------------------------------- fig 6
def fig_ai(folder, out):
    t6 = rd(Path(folder) / "table6.csv")
    labels = [a for a in ("Demucs", "FreeVC") if a in set(t6.attack)]
    if not labels:
        print("[fig6] no Demucs/FreeVC rows in", folder, "- run eval_tables_v2.py --ai")
        return
    ms = methods_in(t6.method)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    w = 0.8 / len(ms)
    x = np.arange(len(labels))
    for i, m in enumerate(ms):
        lab, c, _, _, h = METHODS[m]
        v = [float(t6[(t6.method == m) & (t6.attack == a)]["TPR@1%FPR"].iloc[0])
             if len(t6[(t6.method == m) & (t6.attack == a)]) else np.nan for a in labels]
        ax.bar(x + (i - (len(ms) - 1) / 2) * w, v, w, color="white", edgecolor=c, hatch=h,
               linewidth=0.8, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("TPR @ 1% FPR")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", ncol=2)
    save(fig, out, "fig6_ai_distortions")


# ------------------------------------------------------------------ HSJ inputs
_TENSOR = re.compile(r"tensor\(\s*([-+\deE.naninf]+)[^)]*\)")
COLS = ["idx", "query", "l2", "linf", "acc", "snr", "best_l2", "best_linf", "best_acc",
        "best_snr", "best_visqol"]


def read_query_log(path):
    """Per-query HSJ log. Older logs wrote torch tensors ("tensor(1.2, device='cuda:0')"),
    whose comma breaks the CSV, so the lines are parsed by hand."""
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = _TENSOR.sub(r"\1", line.strip())
            parts = [p.strip() for p in line.split(",")]
            if not parts or not re.match(r"^-?\d", parts[0]):
                continue  # header
            try:
                vals = [float(p) for p in parts[:len(COLS)]]
            except ValueError:
                continue
            if len(vals) == len(COLS):
                rows.append(vals)
    return pd.DataFrame(rows, columns=COLS)


def hsj_inputs(folder):
    """{model: (summary df or None, per-query df or None, tau)} from an HSJ output folder."""
    res = {}
    for f in glob.glob(os.path.join(folder, "**", "*_tau*.csv"), recursive=True):
        name = os.path.basename(f)
        m = re.match(r"(.+?)_tau([\d.]+?)(_summary)?\.csv$", name)
        if not m:
            continue
        model, tau, summ = m.group(1), float(m.group(2)), bool(m.group(3))
        s, q, _ = res.get(model, (None, None, tau))
        if summ:
            s = rd(f)
            s.columns = [c.strip() for c in s.columns]
        else:
            q = read_query_log(f)
        res[model] = (s, q, tau)
    return res


def median_curve(q, col, grid):
    """Median over clips of the running value of `col` at each query budget in `grid`
    (a clip contributes from its first logged query on)."""
    curves = []
    for _, d in q.groupby("idx"):
        d = d.sort_values("query")
        idx = np.searchsorted(d["query"].values, grid, side="right") - 1
        v = np.where(idx >= 0, d[col].values[np.clip(idx, 0, None)], np.nan)
        curves.append(v)
    if not curves:
        return None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns before the first query
        return np.nanmedian(np.vstack(curves), axis=0)


def figs_hsj(folder, out):
    res = hsj_inputs(folder)
    if not res:
        print("[fig7-10] no *_tau*.csv files under", folder)
        return
    print("[hsj] found:", {k: (None if s is None else len(s), None if q is None else len(q), t)
                           for k, (s, q, t) in res.items()})
    keys = methods_in(res)
    qmax = max((q["query"].max() for _, q, _ in res.values() if q is not None and len(q)),
               default=10000)
    grid = np.linspace(0, qmax, 60)
    for col, name, ylab, norm in [("best_acc", "fig7_hsj_score", "Detection score / $\\tau$", True),
                                  ("best_snr", "fig8_hsj_snr", "Best SNR (dB)", False),
                                  ("best_linf", "fig10_linf_distortion",
                                   "Best $\\ell_\\infty$ distance (STFT)", False)]:
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        drawn = False
        for m in keys:
            s, q, tau = res[m]
            if q is None or q.empty:
                continue
            v = median_curve(q, col, grid)
            if v is None:
                continue
            lab, c, ls, mk, _ = METHODS[m]
            ax.plot(grid, v / tau if norm else v, color=c, ls=ls, marker=mk, ms=3, markevery=8,
                    lw=1.6, label=f"{lab} (n={q.idx.nunique()})")
            drawn = True
        if not drawn:
            plt.close(fig)
            print(f"[{name}] no per-query logs")
            continue
        if norm:
            ax.axhline(1.0, color="#888888", ls=":", lw=1.2, label="threshold $\\tau$")
        ax.set_xlabel("Detector queries")
        ax.set_ylabel(ylab)
        ax.legend(loc="best")
        save(fig, out, name)

    # fig 9: outcomes from the summaries
    rows = []
    for m in keys:
        s, _, _ = res[m]
        if s is None or s.empty:
            continue
        ok = s["success"].astype(int)
        rows.append((m, ok.mean(), 1 - ok.mean(), np.nanmedian(s.loc[ok == 1, "best_snr"]), len(s)))
    if not rows:
        print("[fig9] no *_summary.csv files")
        return
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    labels = ["Attack\nsucceeded", "No adversarial\nstart found"]
    w = 0.8 / len(rows)
    x = np.arange(2)
    for i, (m, succ, fail, snr, n) in enumerate(rows):
        lab, c, _, _, h = METHODS[m]
        xs = x + (i - (len(rows) - 1) / 2) * w
        ax.bar(xs, [100 * succ, 100 * fail], w, color="white", edgecolor=c, hatch=h,
               linewidth=0.8, label=f"{lab} (n={n}, median SNR {snr:.1f} dB)")
        for xi, v in zip(xs, [succ, fail]):
            ax.text(xi, 100 * v + 1.5, f"{100 * v:.0f}%", ha="center", va="bottom",
                    fontsize=7, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Clips (%)")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, out, "fig9_attack_outcomes")
    for m, succ, fail, snr, n in rows:
        print(f"[fig9] {m}: n={n} success {succ:.3f} median best SNR {snr:.2f} dB")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise", help="results folder of a --suite noise run (or a merge of several)")
    ap.add_argument("--ai", help="results folder of an --ai run")
    ap.add_argument("--hsj", help="HJSA_spectrogram.py output folder (e.g. HSJ_shift)")
    ap.add_argument("--out", default="paper_edits/latex/files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.noise:
        fig_noise(a.noise, out)
    if a.ai:
        fig_ai(a.ai, out)
    if a.hsj:
        figs_hsj(a.hsj, out)
    if not (a.noise or a.ai or a.hsj):
        ap.print_help()


if __name__ == "__main__":
    main()
