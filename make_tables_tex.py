"""Turn results_merged/table6.csv and table7.csv into LaTeX tables for Section 5.

Usage: python make_tables_tex.py results_merged paper_edits/latex/files [frela_key]
Writes table6_robustness.tex, table7_tamper.tex and, when their CSVs exist,
table_band_attacks.tex, table_energy.tex and table_hp_sweep.tex.

frela_key picks the FreLa score shown in Table 6. The default is frela_shift_B4_lr (the
learned band combiner from eval_tables_v2.add_frela_combiners) if the table has it,
otherwise the max-pooled frela_shift_B4. Table 7 always uses frela_shift_B4, because it
needs the band scores. High-pass sweep rows (HP<f>) are left out of Table 6: they go in
table_hp_sweep.
"""
import sys
from pathlib import Path

import pandas as pd

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
rd = lambda f: pd.read_csv(src / f, keep_default_na=False, na_values=[""])
t6, t7 = rd("table6.csv"), rd("table7.csv")
t6 = t6[~t6.attack.str.fullmatch(r"HP\d+")]  # high-pass sweep rows go in table_hp_sweep
t6 = t6[~t6.attack.str.startswith(("Stop", "Adaptive-k"))]  # band attacks: table_bands
t6 = t6[~t6.attack.str.fullmatch(r"WN[\d.]+")]  # noise-SNR sweep: figure 5
FRELA = sys.argv[3] if len(sys.argv) > 3 else (
    "frela_shift_B4_lr" if "frela_shift_B4_lr" in set(t6.method) else "frela_shift_B4")
print("FreLa score in Table 6:", FRELA)

NAMES = {"None": "None", "Noise": "Gaussian noise", "Lowpass": "Low-pass (3\\,kHz)",
         "Highpass": "High-pass (5\\,kHz)", "Bandpass": "Band-pass (3--5\\,kHz)",
         "Speed(0.8x)": "Time-stretch (0.8$\\times$)", "Speed(1.2x)": "Time-stretch (1.2$\\times$)",
         "Pitch": "Pitch shift (+2 st)", "Boost": "Boost ($\\times$2)", "Duck": "Duck ($\\times$0.5)",
         "Echo": "Echo", "Mask": "Mask (10\\%)", "Pink": "Pink noise", "White": "White noise",
         "Smooth": "Smooth (Savitzky--Golay)", "Resampled": "Resample (8\\,kHz)",
         "Downsampled": "Down-sample (decimate)", "Cropped": "Crop (50\\%)",
         "Concat": "Concatenate", "EnCodec": "EnCodec (6\\,kbps)",
         "Demucs": "Demucs", "FreeVC": "FreeVC"}
METHODS = [("audioseal", "AudioSeal~\\cite{roman2024proactive}"),
           ("wavmark", "WavMark~\\cite{chen2024wavmarkwatermarkingaudiogeneration}"),
           ("timbre", "Timbre~\\cite{timbrewatermarking-ndss2024}"),
           (FRELA, "\\ours (ours)")]
# Methods whose runs are still pending: shown as red placeholder columns/rows until their
# results are in the CSVs, so the layout of the paper does not change when they arrive.
PLACEHOLDER = {"timbre", "silentcipher", "audiowmark"}
# Extra baselines that appear only in the band-attack and energy tables (Table 6 would be
# too wide); they are placeholders there until their runs are in.
RED = r"\red{--}"
METHODS = [(k, v) for k, v in METHODS if k in set(t6.method) or k == "timbre"]
ph6 = {k for k, _ in METHODS if k not in set(t6.method)}
COLS = ["TPR@1%FPR", "TPR@0.1%FPR", "AUC", "FPR_attacked@1%"]
order = t6.attack.drop_duplicates().tolist()
f2 = lambda v: f"{v:.2f}"

# ---------------------------------------------------------------- Table 6
n = {k: int(t6[t6.method == k].n.iloc[0]) for k, _ in METHODS if k not in ph6}
L = [r"\begin{table*}[t]", r"\small",
     r"\caption{Robustness on LibriSpeech test-clean. For each method, one threshold is calibrated on clean "
     r"(unwatermarked, unattacked) audio at 1\% or 0.1\% FPR and is kept fixed for every transformation. "
     r"TPR: fraction of watermarked clips detected after the transformation. "
     r"FPR$_a$: fraction of clean clips detected after the same transformation, at the 1\% threshold "
     r"(values far above 0.01 mean the transformation itself triggers the detector). "
     r"Bold marks the best TPR@1\% in each row when methods differ by more than 0.02. "
     + ", ".join(f"{v.split('~')[0]}: " + (r"\red{pending}" if k in ph6 else f"$n={n[k]}$")
                 for k, v in METHODS) + ".}",
     r"\label{tab::compare}", r"\centering", r"\setlength{\tabcolsep}{4pt}",
     *([r"\resizebox{\textwidth}{!}{%"] if len(METHODS) > 3 else []),
     r"\begin{tabular}{l|" + "|".join(["cccc"] * len(METHODS)) + "}", r"\toprule",
     " & " + " & ".join(
         f"\\multicolumn{{4}}{{c{'|' if i < len(METHODS) - 1 else ''}}}{{\\textbf{{{v}}}}}"
         for i, (_, v) in enumerate(METHODS)) + r" \\",
     "Transformation & " + " & ".join(["TPR@1\\% & TPR@0.1\\% & AUC & FPR$_a$"] * len(METHODS)) + r" \\",
     r"\midrule"]
piv = {c: t6.pivot(index="attack", columns="method", values=c) for c in COLS}
for a in order:
    best = piv["TPR@1%FPR"].loc[a, [k for k, _ in METHODS if k not in ph6]]
    differ = best.max() - best.min() > 0.02
    cells = []
    for k, _ in METHODS:
        if k in ph6:
            cells += [RED] * len(COLS)
            continue
        for c in COLS:
            v = f2(piv[c].loc[a, k])
            if c == "TPR@1%FPR" and differ and piv[c].loc[a, k] >= best.max() - 0.005:
                v = f"\\textbf{{{v}}}"
            cells.append(v)
    L.append(f"{NAMES.get(a, a)} & " + " & ".join(cells) + r" \\")
    if a == "None":
        L.append(r"\midrule")
L.append(r"\midrule")
att = [a for a in order if a != "None"]
avg = [RED if k in ph6 else f2(piv[c].loc[att, k].mean()) for k, _ in METHODS for c in COLS]
L += ["Average (excl.\\ None) & " + " & ".join(avg) + r" \\", r"\bottomrule", r"\end{tabular}"]
L += (["}"] if len(METHODS) > 3 else []) + [r"\end{table*}"]
(dst / "table6_robustness.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- Table 7
t7 = t7[t7.method == "frela_shift_B4"].set_index("attack").loc[[a for a in order if a in set(t7.attack)]]
L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
     r"\caption{Band-wise tampering inference of \ours on LibriSpeech test-clean ($n=1{,}000$). "
     r"Flag: fraction of clips flagged as modified (at least one band below $\tau$). On the unmodified "
     r"row it is the false-alarm rate; on every other row it is the tampering detection rate (TDR). "
     r"Band columns: fraction of clips whose watermark is still detected in that band; "
     r"\textcolor{gray}{gray} marks bands detected in fewer than half of the clips. Same $\tau$ as "
     r"Table~\ref{tab::compare} (1\% FPR).}",
     r"\label{tab:tdr}",
     r"\begin{tabular}{l|c|cccc}", r"\toprule",
     r" & & \multicolumn{4}{c}{\textbf{Band still detected}} \\",
     r"Transformation & \textbf{Flag} & 0--2\,kHz & 2--4\,kHz & 4--6\,kHz & 6--8\,kHz \\", r"\midrule"]
for a, r in t7.iterrows():
    bands = []
    for i in range(4):
        v = r[f"band{i}_det"]
        bands.append(f2(v) if v >= 0.5 else f"\\textcolor{{gray}}{{{f2(v)}}}")
    name = "None (false alarm)" if a == "None" else NAMES.get(a, a)
    L.append(f"{name} & {f2(r.flag_rate)} & " + " & ".join(bands) + r" \\")
    if a == "None":
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\vspace{-6pt}", r"\end{table}"]
(dst / "table7_tamper.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", dst / "table6_robustness.tex", dst / "table7_tamper.tex")

# ------------------------------------------- Table: band removal + band-aware attacker
# Uses the max-pooled FreLa detector (the one the adaptive attacker queried).
BAND_KHZ = ["0--2", "2--4", "4--6", "6--8"]
FRELA_MAX = "frela_shift_B4"
BM = [(k, v) for k, v in [("audioseal", "AudioSeal"), ("wavmark", "WavMark"),
                          ("timbre", "Timbre"), ("silentcipher", "SilentCipher"),
                          ("audiowmark", "audiowmark"), (FRELA_MAX, "\\ours")]]
f2n = lambda v: "--" if pd.isna(v) else f"{v:.2f}"
f1n = lambda v: "--" if pd.isna(v) else f"{v:.1f}"


def removed_khz(s):
    """'[0, 2] (57%)' -> '0--2, 4--6\\,kHz (57\\%)'."""
    if not isinstance(s, str) or not s.startswith("["):
        return "--"
    idx, share = s.split("] ")
    ks = [int(k) for k in idx.strip("[").split(",") if k.strip()]
    return ", ".join(BAND_KHZ[k] for k in ks) + "\\,kHz " + share.replace("%", "\\%")


if (src / "table_bands.csv").exists():
    tb = rd("table_bands.csv").set_index("attack")
    BM = [(k, v) for k, v in BM if f"{k}:TPR@1%FPR" in tb or k in PLACEHOLDER]
    phb = {k for k, _ in BM if f"{k}:TPR@1%FPR" not in tb}
    rows_stop = [a for a in tb.index if a.startswith("Stop")]
    rows_ad = [a for a in tb.index if a.startswith("Adaptive-k")]
    nm = len(BM)
    L = [r"\begin{table*}[t]", r"\small",
         r"\caption{Band removal on LibriSpeech test-clean. \emph{Remove band}: one 2\,kHz band is "
         r"zeroed on \ours's own STFT grid (brick-wall, the strongest band removal against \ours). "
         r"\emph{Band-aware}: the attacker knows the band layout, tries every way of "
         r"removing $k$ of the 4 bands (up to 6 detector queries per clip), and keeps the one with "
         r"the lowest detection score of the attacked method; the bands it removes most often are "
         r"given below the method's TPR. TPR at the 1\%-FPR threshold of Table~\ref{tab::compare}. "
         r"STOI and PESQ: the attacked audio against its input, i.e., the speech damage the attacker "
         r"must accept (single-band removal: measured on clean speech, the same for every method). "
         r"\ours is attacked through its max-pooled detector.}",
         r"\label{tab:band_attacks}", r"\centering", r"\setlength{\tabcolsep}{4pt}",
         *([r"\resizebox{\textwidth}{!}{%"] if nm > 3 else []),
         r"\begin{tabular}{l|" + "|".join(["ccc"] * nm) + "}", r"\toprule",
         " & " + " & ".join(
             f"\\multicolumn{{3}}{{c{'|' if i < nm - 1 else ''}}}{{\\textbf{{{v}}}}}"
             for i, (_, v) in enumerate(BM)) + r" \\",
         "Attack & " + " & ".join(["TPR & STOI & PESQ"] * nm) + r" \\", r"\midrule"]

    def tpr_cells(a):
        tprs = [None if m in phb else tb.loc[a, f"{m}:TPR@1%FPR"] for m, _ in BM]
        real = [v for v in tprs if v is not None]
        best = max(real)
        return [RED if v is None else
                f"\\textbf{{{f2n(v)}}}" if best - min(real) > 0.02 and v >= best - 0.005
                else f2n(v) for v in tprs]

    for a in rows_stop:
        k = int(a[4])  # 'Stop0-2k' -> start frequency in kHz (0,2,4,6)
        q = f"{f2n(tb.loc[a].get('clean_stoi'))} & {f2n(tb.loc[a].get('clean_pesq'))}"
        L.append(f"Remove {BAND_KHZ[k // 2]}\\,kHz & " +
                 " & ".join(f"{t} & {q}" for t in tpr_cells(a)) + r" \\")
        # (single-band STOI/PESQ is measured on clean speech, so it is known for every method)
    if rows_ad:
        L.append(r"\midrule")
    for a in rows_ad:
        k = a.split("k")[-1]
        cells, rem = [], []
        for (m, _), t in zip(BM, tpr_cells(a)):
            if m in phb:
                cells.append(f"{RED} & {RED} & {RED}")
                rem.append(f"\\multicolumn{{3}}{{c{'|' if len(rem) < nm - 1 else ''}}}{{}}")
                continue
            cells.append(f"{t} & {f2n(tb.loc[a].get(f'{m}:attacked_stoi'))}"
                         f" & {f2n(tb.loc[a].get(f'{m}:attacked_pesq'))}")
            rem.append(f"\\multicolumn{{3}}{{c{'|' if len(rem) < nm - 1 else ''}}}"
                       f"{{\\scriptsize\\textcolor{{gray}}{{{removed_khz(tb.loc[a].get(f'{m}:top_removed'))}}}}}")
        L.append(f"Band-aware, remove {k} of 4 & " + " & ".join(cells) + r" \\")
        L.append(" & " + " & ".join(rem) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"] + (["}"] if nm > 3 else []) + [r"\vspace{-4pt}", r"\end{table*}"]
    (dst / "table_band_attacks.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", dst / "table_band_attacks.tex")

# ------------------------------------------- Table: watermark energy per band
if (src / "table_energy.csv").exists():
    te = rd("table_energy.csv").set_index("method")
    NM = {"audioseal": "AudioSeal~\\cite{roman2024proactive}",
          "wavmark": "WavMark~\\cite{chen2024wavmarkwatermarkingaudiogeneration}",
          "timbre": "Timbre~\\cite{timbrewatermarking-ndss2024}",
          "silentcipher": "SilentCipher~\\cite{singh2024silentcipher}",
          "audiowmark": "audiowmark~\\cite{westerfeld2020audiowmark}",
          FRELA_MAX: "\\ours (ours)"}
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Where each method places its watermark: share (\%) of the watermark residual "
         r"energy $\|x^\omega - x\|^2$ in each 2\,kHz band, mean $\pm$ std over LibriSpeech "
         r"test-clean clips.}",
         r"\label{tab:energy_all}",
         r"\begin{tabular}{l|c|cccc}", r"\toprule",
         r"Method & $n$ & 0--2\,kHz & 2--4\,kHz & 4--6\,kHz & 6--8\,kHz \\", r"\midrule"]
    for m in [m for m in NM if m in te.index or m in PLACEHOLDER]:
        if m not in te.index:
            L.append(f"{NM[m]} & {RED} & " + " & ".join([RED] * 4) + r" \\")
            continue
        cells = [f"{te.loc[m, f'band{k}_mean']:.1f} $\\pm$ {te.loc[m, f'band{k}_std']:.1f}"
                 for k in range(4)]
        L.append(f"{NM[m]} & {int(te.loc[m, 'n'])} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{-6pt}", r"\end{table}"]
    (dst / "table_energy.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", dst / "table_energy.tex")

# ------------------------------------------- Table: high-pass cutoff sweep
if (src / "table_hp_sweep.csv").exists():
    hs = rd("table_hp_sweep.csv").sort_values("cutoff_Hz")
    HM = [(k, v) for k, v in [("audioseal", "AudioSeal"), ("wavmark", "WavMark"),
                              ("timbre", "Timbre"), (FRELA_MAX, "\\ours")]
          if f"{k}:TPR@1%FPR" in hs or k == "timbre"]
    phh = {k for k, _ in HM if f"{k}:TPR@1%FPR" not in hs}
    nmh = len(HM)
    L = [r"\begin{table*}[t]" if nmh > 2 else r"\begin{table}[t]", r"\centering", r"\small",
         r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{High-pass cutoff sweep on LibriSpeech test-clean. STOI and PESQ: damage the filter "
         r"does to clean speech. TPR@1\%FPR uses each method's threshold from Table~\ref{tab::compare}; "
         r"FPR$_a$: original clips detected after the same filter. Fifth-order zero-phase Butterworth filters.}",
         r"\label{tab:hp_sweep}",
         r"\begin{tabular}{c|cc|" + "|".join(["ccc"] * nmh) + "}", r"\toprule",
         r" & \multicolumn{2}{c|}{\textbf{Speech}} & " + " & ".join(
             f"\\multicolumn{{3}}{{c{'|' if i < nmh - 1 else ''}}}{{\\textbf{{{v}}}}}"
             for i, (_, v) in enumerate(HM)) + r" \\",
         r"Cutoff (kHz) & STOI & PESQ & " + " & ".join(["TPR & AUC & FPR$_a$"] * nmh) + r" \\",
         r"\midrule"]
    for _, r in hs.iterrows():
        cut = "--" if r.cutoff_Hz == 0 else f"{r.cutoff_Hz / 1000:g}"
        cells = [cut, f2n(r.get("clean_stoi")), f2n(r.get("clean_pesq"))]
        for k, _ in HM:
            if k in phh:
                cells += [RED] * 3
                continue
            cells += [f2n(r[f"{k}:TPR@1%FPR"]), f2n(r[f"{k}:AUC"]), f2n(r[f"{k}:FPR_attacked@1%"])]
        L.append(" & ".join(cells) + r" \\")
        if r.cutoff_Hz == 0:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\vspace{-6pt}",
          r"\end{table*}" if nmh > 2 else r"\end{table}"]
    (dst / "table_hp_sweep.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", dst / "table_hp_sweep.tex")
