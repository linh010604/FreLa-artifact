# FreLa: Frequency-Layered Audio Watermarking — Artifact

Code and results for the paper *FreLa: Frequency-Layered Audio Watermarking for Robust
Content Authentication* (anonymous submission).

FreLa wraps a base watermarker (AudioSeal) so that each 2 kHz band of the speech spectrum
carries its own complete watermark. Detection max-pools the per-band detector scores, and
the per-band scores also indicate which bands were removed (tampering inference).

## Contents

| File | Purpose |
|---|---|
| `frela_shift.py` | FreLa: band splitting, shift to baseband, embedding with AudioSeal, shift back, band-wise detection |
| `eval_tables_v2.py` | Main evaluation: robustness (19 transformations), band removal and band-aware attacker, high-pass sweep, tampering detection, quality (SI-SNR, STOI, PESQ), threshold calibration |
| `HJSA_spectrogram.py`, `hop_skip_jump.py` | HopSkipJump decision-based black-box attack (adapted from the Adversarial Robustness Toolbox, MIT license) |
| `attacking.py` | Optional neural transformations (Demucs, FreeVC), used only with `--ai` |
| `make_tables_tex.py` | Builds the LaTeX tables from the result CSVs |
| `make_figures.py`, `fig_attack_scenario.py` | Builds the figures |
| `results/main/` | Result tables reported in the paper (FreLa, AudioSeal, WavMark, Timbre) |
| `results/hp_sweep/` | High-pass cutoff sweep results |

## Setup

Python 3.10+ with a CUDA GPU is recommended (CPU works but is slow).

```bash
pip install -r requirements.txt
```

**Data.** Download LibriSpeech `test-clean` from https://www.openslr.org/12 (CC BY 4.0)
and extract it. Below, `DATA=/path/to/LibriSpeech/test-clean`.

**Baselines.** AudioSeal, WavMark and EnCodec are installed by pip and download their
public checkpoints on first use. For Timbre, clone the authors' public repository into
this folder and place their 30-bit checkpoint as follows:

```bash
git clone https://github.com/TimbreWatermarking/TimbreWatermarking
# expected checkpoint:
# TimbreWatermarking/watermarking_model/results/ckpt/pth/compressed_none-conv2_ep_20_2023-02-14_02_24_57.pth.tar
```

## Reproducing the results

Each run samples the same 1,000 utterances (fixed seed), embeds a per-clip 16-bit message,
calibrates one threshold per method on clean audio at 1% and 0.1% FPR, and writes
`scores.csv`, `table6.csv` (robustness), `table7.csv` (tampering), `table_quality.csv`
and `thresholds.json` to `--out`.

```bash
# Robustness, tampering and quality (Tables: robustness, tampering, quality)
python eval_tables_v2.py --data $DATA --n 1000 --methods frela audioseal --out runs/libri
python eval_tables_v2.py --data $DATA --n 300  --methods wavmark          --out runs/wavmark
python eval_tables_v2.py --data $DATA --n 1000 --methods timbre           --out runs/timbre

# Band removal and band-aware attacker
python eval_tables_v2.py --data $DATA --n 1000 --suite bands --methods frela audioseal --out runs/bands
python eval_tables_v2.py --data $DATA --n 500  --suite bands --methods wavmark         --out runs/bands_wavmark
python eval_tables_v2.py --data $DATA --n 300  --suite bands --methods timbre --adaptive_k 1 2 3 --no_combiners --out runs/bands_timbre

# High-pass sweep
python eval_tables_v2.py --data $DATA --n 300 --methods frela audioseal wavmark \
    --hp_sweep 500 750 1000 1250 1500 2000 3000 --out runs/hpsweep
python eval_tables_v2.py --data $DATA --n 300 --methods timbre \
    --hp_sweep 500 750 1000 1250 1500 2000 3000 --no_combiners --out runs/hpsweep_timbre

# Ablation on the number of bands
python eval_tables_v2.py --data $DATA --n 1000 --methods frela --n_bands 2 --suite bands --stop_grid 4 --adaptive_k --out runs/B2
python eval_tables_v2.py --data $DATA --n 1000 --methods frela --n_bands 8 --suite bands --stop_grid 4 --adaptive_k --out runs/B8
```

Runs over different methods are merged into one set of tables without re-running:

```bash
python eval_tables_v2.py --data $DATA --from_scores runs/libri/scores.csv runs/wavmark/scores.csv runs/timbre/scores.csv --out runs/merged
```

HopSkipJump black-box attack (200 clips, 5 s, 10,000 queries, calibrated threshold at 1% FPR):

```bash
python HJSA_spectrogram.py --model frela_shift --n_bands 4 --data $DATA \
    --thresholds runs/libri/thresholds.json --fpr 0.01 --testset_size 200 --blackbox_folder HSJ_shift
python HJSA_spectrogram.py --model audioseal --data $DATA \
    --thresholds runs/libri/thresholds.json --fpr 0.01 --testset_size 200 --blackbox_folder HSJ_shift
```

Tables and figures:

```bash
python make_tables_tex.py results/main tables_out
python make_figures.py --hsj outputs/FreLa_shift/HSJ_shift --out figures_out
```

## Expected results

`results/main/` holds the tables reported in the paper. Re-running the commands above
should reproduce them up to small differences from GPU non-determinism and library
versions. WavMark and Timbre are evaluated on fewer clips because they decode slowly.

## Licenses of third-party components

- LibriSpeech: CC BY 4.0. Not redistributed here.
- AudioSeal, WavMark, Timbre, EnCodec, Demucs, FreeVC: used through their public releases
  under their own licenses. Not redistributed here.
- `hop_skip_jump.py`: adapted from the Adversarial Robustness Toolbox (MIT).
