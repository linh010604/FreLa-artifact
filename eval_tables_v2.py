"""
Evaluation for the robustness and tampering tables of the FreLa paper.

Protocol:
  * Every score is computed on the attacked audio only.
  * FreLa uses frequency shifting (frela_shift.embed_shifted / detect_shifted); band
    scores are per band.
  * One threshold per method, calibrated on clean (unwatermarked, unattacked) audio at a
    target FPR (1% and 0.1%), then held fixed for every attack.
  * Positives and negatives are the same clips (watermarked vs. not), embedded on the fly.
  * Transformations follow the appendix table of the paper; see TRANSFORM NOTES below.
  * Per-band scores are saved, so the tampering table comes from the same run.
  * FreLa also saves the full-band score and each band's soft-bit correlation with the key.
    From these, three derived methods are added (see add_frela_combiners): _stouffer,
    _bits and _lr. All three are cross-fitted by clip.

Usage:
  python eval_tables_v2.py --data /path/to/LibriSpeech/test-clean --n 1000 \
      --methods frela audioseal wavmark --out results_v2
  python eval_tables_v2.py --data ... --n 1000 --ai          # also Demucs + FreeVC (slow)

Outputs in --out:
  scores.csv          one row per (method, clip, attack, label) with the score and band scores
  table6.csv / .md    TPR@1%FPR, TPR@0.1%FPR, FPR on attacked clean audio, AUC, bit acc
  table7.csv / .md    FreLa tampering detection rate and false-alarm rate per attack
  thresholds.json     calibrated thresholds
"""
import argparse
import itertools
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.signal import butter, savgol_filter, sosfiltfilt
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from frela_shift import _istft, _stft, _to_baseband, band_edges, embed_shifted

SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_clips(folder, n, seed, max_sec):
    files = sorted(p for ext in ("*.wav", "*.flac") for p in Path(folder).rglob(ext))
    if not files:
        raise SystemExit(f"No .wav/.flac files under {folder}")
    random.Random(seed).shuffle(files)
    clips = []
    for f in files[:n]:
        x, sr = torchaudio.load(str(f))
        x = x.mean(0, keepdim=True)
        if sr != SR:
            x = torchaudio.functional.resample(x, sr, SR)
        if max_sec:
            x = x[:, : int(max_sec * SR)]
        clips.append((f.stem, x.unsqueeze(0)))  # [1,1,T]
    return clips


# ----------------------------------------------------------------------- transforms
# TRANSFORM NOTES (differences from attacking.apply_transformations):
#  - Resampled / Downsampled: the old code returned 8 kHz-length audio and the detector was
#    told it was 16 kHz, i.e. a 2x speed-up. Here both go 16k -> 8k -> back to 16k:
#    "Resampled" with an anti-aliasing resampler, "Downsampled" by naive decimation
#    (every 2nd sample, aliasing) followed by linear upsampling.
#  - Smooth: the old code was a 20-1500 Hz band-pass; Table 8 says Savitzky-Golay (101, 3).
#    Here it follows Table 8. Use --legacy_smooth to get the old band-pass.
#  - Pink: real 1/f noise (std 0.01) instead of a second white-noise draw.
#  - EnCodec: only the version resampled back to 16 kHz (the old "nosmooth" variant fed
#    24 kHz audio to a 16 kHz detector).
#  - HopSkipJump is NOT run here; it stays in hop_skip_jump.py.
def _filt(x, lo, hi, order=5):
    if lo is None:
        sos = butter(order, hi, btype="low", fs=SR, output="sos")
    elif hi is None:
        sos = butter(order, lo, btype="high", fs=SR, output="sos")
    else:
        sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    y = sosfiltfilt(sos, x.squeeze().cpu().numpy()).copy()
    return torch.tensor(y, dtype=x.dtype).view(1, 1, -1)


def _pink(n, std, gen):
    white = torch.randn(n, generator=gen)
    f = torch.fft.rfftfreq(n)
    f[0] = f[1]
    pink = torch.fft.irfft(torch.fft.rfft(white) / f.sqrt(), n)
    return (pink / pink.std() * std).view(1, 1, -1)


def _time_stretch(x, rate):
    w = torch.hann_window(1024)
    spec = torch.stft(x.view(1, -1), 1024, 256, window=w, return_complex=True)
    spec = torchaudio.transforms.TimeStretch(n_freq=513, hop_length=256, fixed_rate=rate)(spec)
    return torch.istft(spec, 1024, 256, window=w).view(1, 1, -1)


# ------------------------------------------------------------- band-removal attacks
# The attacker removes whole 2 kHz bands by zeroing STFT bins on the SAME grid FreLa uses
# (n_fft=1024, hop=256, 128-bin bands). This is the strongest band removal against FreLa:
# the removed region matches its bands exactly, with brick-wall edges.
def band_label(k, n_bands=4):
    w = (SR / 2) / n_bands / 1000
    return f"{k * w:g}-{(k + 1) * w:g}k"


@torch.no_grad()
def remove_bands(x, bands, n_bands=4):
    """x: [1,1,T]. Zero the STFT bins of every band index in `bands`; same length out."""
    if not bands:
        return x
    X = _stft(x)
    edges = band_edges(n_bands)
    for k in bands:
        lo, hi = edges[k]
        X[:, lo:hi] = 0
    return _istft(X, x.shape[-1])


def adaptive_band_attack(method, sig, msg, k, n_bands=4):
    """Band-aware attacker with score access: tries every way of removing k of the
    n_bands bands, queries the detector, and keeps the removal with the lowest score
    (C(n_bands, k) queries). Returns (detect result, attacked audio, removed bands)."""
    best = None
    for S in itertools.combinations(range(n_bands), k):
        y = remove_bands(sig, S, n_bands)
        res = method.detect(y.float(), msg)
        if best is None or res[0] < best[0][0]:
            best = (res, y, S)
    return best


def band_energy(x, wm, n_bands=4):
    """Share (%) of watermark residual energy (wm - x) in each band."""
    R = _stft((wm - x).float()).abs() ** 2
    e = torch.stack([R[:, lo:hi].sum() for lo, hi in band_edges(n_bands)])
    return (100 * e / e.sum().clamp_min(1e-12)).tolist()


SUITES = ("standard", "bands", "all", "noise")
NOISE_SWEEP = [40, 30, 25, 20, 15, 10, 5]  # dB SNR of added white noise (suite "noise")


class Attacks:
    def __init__(self, use_ai=False, legacy_smooth=False, hp_sweep=(), suite="standard",
                 n_bands=4, noise_sweep=NOISE_SWEEP):
        self.suite = suite
        self.n_bands = n_bands
        self.use_ai = use_ai
        self.legacy_smooth = legacy_smooth
        self.hp_sweep = list(hp_sweep)
        self.noise_sweep = list(noise_sweep)
        if suite in ("bands", "noise"):  # no codec / pitch / AI models needed
            return
        from encodec import EncodecModel

        self.encodec = EncodecModel.encodec_model_24khz().eval()
        self.encodec.set_target_bandwidth(6.0)
        self.pitch = torchaudio.transforms.PitchShift(SR, n_steps=2)
        if use_ai:
            import attacking  # heavy imports (TTS, demucs) only when asked

            self._demucs = attacking.demucs_separation
            self._freevc = attacking.yourtts_vc_transform

    @torch.no_grad()
    def __call__(self, x, seed):
        """x: [1,1,T] on CPU. Returns {name: [1,1,T']} on CPU."""
        out = {"None": x}
        if self.suite in ("bands", "all"):
            for k in range(self.n_bands):  # remove one band
                out[f"Stop{band_label(k, self.n_bands)}"] = remove_bands(x, [k], self.n_bands)
        if self.suite == "bands":
            return out
        g = torch.Generator().manual_seed(seed)
        if self.suite == "noise":  # white noise at a fixed SNR relative to the clip's power
            p = x.pow(2).mean()
            for snr in self.noise_sweep:
                n = torch.randn(x.shape, generator=g)
                out[f"WN{snr:g}"] = x + n * torch.sqrt(p / 10 ** (snr / 10) / n.pow(2).mean())
            return out
        T = x.shape[-1]
        out["Noise"] = x + torch.randn(x.shape, generator=g) * 0.01
        out["Lowpass"] = _filt(x, None, 3000)
        out["Highpass"] = _filt(x, 5000, None)
        out["Bandpass"] = _filt(x, 3000, 5000)
        for f in self.hp_sweep:  # cutoff sweep: where does AudioSeal fail vs. speech quality?
            out[f"HP{int(f)}"] = _filt(x, f, None)
        out["Speed(0.8x)"] = _time_stretch(x, 0.8)
        out["Speed(1.2x)"] = _time_stretch(x, 1.2)
        out["Pitch"] = self.pitch(x)
        out["Boost"] = x * 2.0
        out["Duck"] = x * 0.5
        echo = torch.zeros_like(x)
        echo[..., 500:] = x[..., :-500] * 0.6
        out["Echo"] = x + echo
        m = x.clone()
        m[..., torch.randint(0, T, (int(T * 0.1),), generator=g)] = 0
        out["Mask"] = m
        out["Pink"] = x + _pink(T, 0.01, g)
        out["White"] = x + torch.randn(x.shape, generator=g) * 0.02
        if self.legacy_smooth:
            out["Smooth"] = _filt(x, 20, 1500)
        else:
            sm = savgol_filter(x.squeeze().numpy(), 101, 3).copy()
            out["Smooth"] = torch.tensor(sm, dtype=x.dtype).view(1, 1, -1)
        half = torchaudio.functional.resample(x, SR, SR // 2)
        out["Resampled"] = torchaudio.functional.resample(half, SR // 2, SR)[..., :T]
        dec = x[..., ::2]
        out["Downsampled"] = torch.nn.functional.interpolate(
            dec, size=T, mode="linear", align_corners=False)
        out["Cropped"] = x[..., : T // 2]
        out["Concat"] = torch.cat([x, x], dim=-1)
        w24 = torchaudio.functional.resample(x, SR, 24000)
        dec24 = self.encodec.decode(self.encodec.encode(w24))
        out["EnCodec"] = torchaudio.functional.resample(dec24, 24000, SR)[..., :T]
        if self.use_ai:
            try:
                out["Demucs"] = self._demucs(x.view(1, -1), SR).view(1, 1, -1).float()
            except Exception as e:  # noqa: BLE001
                print("Demucs failed:", e)
            try:
                vc = self._freevc(x.view(1, -1), SR)
                vc_sr = 24000  # freevc24 output rate
                out["FreeVC"] = torchaudio.functional.resample(vc, vc_sr, SR).view(1, 1, -1)
            except Exception as e:  # noqa: BLE001
                print("FreeVC failed:", e)
        return out


# -------------------------------------------------------------------------- quality
def _si_snr(ref, deg, eps=1e-8):
    ref, deg = ref - ref.mean(), deg - deg.mean()
    proj = (ref @ deg) / (ref @ ref + eps) * ref
    return float(10 * np.log10((proj @ proj) / ((deg - proj) @ (deg - proj) + eps) + eps))


def quality(ref, deg):
    """STOI (0-1), wide-band PESQ (-0.5..4.5) and SI-SNR (dB) of `deg` against `ref`,
    both [1,1,T] at 16 kHz. Same settings as metrics.py (stoi extended=False, pesq 'wb').
    Attacks that change the length (Speed, Cropped, Concat) give NaN: there is no
    sample-aligned reference for them."""
    from pesq import pesq
    from pystoi.stoi import stoi

    r = ref.detach().view(-1).double().cpu().numpy()
    d = deg.detach().view(-1).double().cpu().numpy()
    q = {"stoi": float("nan"), "pesq": float("nan"), "si_snr": float("nan")}
    if len(r) != len(d):
        return q
    q["si_snr"] = _si_snr(r, d)
    try:
        q["stoi"] = float(stoi(r, d, SR, extended=False))
    except Exception:  # noqa: BLE001  (e.g. silent output)
        pass
    try:
        q["pesq"] = float(pesq(SR, r, d, "wb"))
    except Exception:  # noqa: BLE001  (PESQ raises on output with no detectable speech)
        pass
    return q


# -------------------------------------------------------------------------- methods
class AudioSealMethod:
    name = "audioseal"

    def __init__(self):
        from audioseal import AudioSeal

        self.gen = AudioSeal.load_generator("audioseal_wm_16bits").to(DEVICE).eval()
        self.det = AudioSeal.load_detector("audioseal_detector_16bits").to(DEVICE).eval()

    @torch.no_grad()
    def embed(self, x, msg):
        x = x.to(DEVICE)
        return (x + self.gen.get_watermark(x, SR, message=msg.to(DEVICE))).cpu()

    @torch.no_grad()
    def detect(self, y, msg):
        p, m = self.det.detect_watermark(y.to(DEVICE), SR)
        return float(p), _bitacc(m, msg), None


class FreLaMethod(AudioSealMethod):
    """Shift method: each band moved to 0-2 kHz, unmodified AudioSeal, max-pool."""

    def __init__(self, n_bands=4, include_full=True):
        super().__init__()
        self.n_bands = n_bands
        self.include_full = include_full
        self.name = f"frela_shift_B{n_bands}"

    @torch.no_grad()
    def embed(self, x, msg):
        wm, _ = embed_shifted(self.gen, x.to(DEVICE), SR, message=msg.to(DEVICE),
                              n_bands=self.n_bands)
        return wm.cpu()

    @torch.no_grad()
    def detect(self, y, msg):
        """Max-pooled score (as before), plus extras for the combiners:
        full_score = full-band detector prob; bit_corr = per-candidate (bands..., full)
        soft-bit correlation with the key, mean((2p-1)(2k-1)) in [-1, 1]."""
        y = y.to(DEVICE)
        T = y.shape[-1]
        Y = _stft(y)
        cand_p, cand_m = [], []
        for lo, hi in band_edges(self.n_bands):
            p, soft = _detect_soft(self.det, _istft(_to_baseband(Y, lo, hi), T))
            cand_p.append(p)
            cand_m.append(soft)
        band_p = list(cand_p)
        p_full, soft_full = _detect_soft(self.det, y)
        if self.include_full:
            cand_p.append(p_full)
            cand_m.append(soft_full)
        k = int(np.argmax(cand_p))
        key = msg.view(-1).float() * 2 - 1
        corr = [float(((m * 2 - 1) * key).mean()) for m in cand_m[: self.n_bands] + [soft_full]]
        extra = {"full_score": p_full, "bit_corr": corr}
        return cand_p[k], _bitacc(cand_m[k], msg), band_p, extra


class WavMarkMethod:
    """Score = bit accuracy of the decoded 16-bit payload (0 if no payload is found)."""

    name = "wavmark"

    def __init__(self):
        import wavmark

        self.wm = wavmark
        self.model = wavmark.load_model().to(DEVICE)

    def embed(self, x, msg):
        payload = msg.view(-1).numpy().astype(int)
        y, _ = self.wm.encode_watermark(self.model, x.view(-1).numpy(), payload,
                                        show_progress=False)
        return torch.tensor(y, dtype=torch.float32).view(1, 1, -1)

    def detect(self, y, msg):
        dec, _ = self.wm.decode_watermark(self.model, y.view(-1).numpy(), show_progress=False)
        if dec is None:
            return 0.0, 0.0, None
        acc = float((np.asarray(dec) == msg.view(-1).numpy()).mean())
        return acc, acc, None


TIMBRE_DIR = Path(__file__).resolve().parent / "TimbreWatermarking" / "watermarking_model"
TIMBRE_CKPT = "compressed_none-conv2_ep_20_2023-02-14_02_24_57.pth.tar"  # 30-bit model
TIMBRE_SR = 22050  # Timbre was trained on 22.05 kHz audio (config/process.yaml)


class TimbreMethod:
    """Timbre watermarking (Liu et al., NDSS 2024), conv2mel model.

    Score = bit accuracy of the decoded payload, as for WavMark (Timbre has no separate
    detection probability). The payload length comes from the checkpoint: 30 bits for the
    2023-02-14 model, 10 for the 2023-01-17 one. The harness's 16-bit message is expanded
    to that length with an RNG seeded by the message, so each clip has its own fixed key.
    Audio is resampled 16 kHz -> 22.05 kHz for the model and back."""

    name = "timbre"

    def __init__(self, ckpt=None):
        import yaml

        from TimbreWatermarking.watermarking_model.model.conv2_mel_modules import (
            Decoder, Encoder)

        ckpt = Path(ckpt) if ckpt else TIMBRE_DIR / "results" / "ckpt" / "pth" / TIMBRE_CKPT
        state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        self.nbits = state["encoder"]["msg_linear_in.fc_layer.fc_layer.linear.weight"].shape[1]

        def cfg(name):
            with open(TIMBRE_DIR / "config" / name) as f:
                return yaml.safe_load(f)

        pc, mc = cfg("process.yaml"), cfg("model.yaml")
        mc["robust"] = 0  # no training-time distortion layer in the decoder
        win, emb = pc["audio"]["win_len"], mc["dim"]["embedding"]
        lay = mc["layer"]
        # Decoder() loads its HiFi-GAN vocoder from paths relative to watermarking_model/
        cwd = os.getcwd()
        os.chdir(TIMBRE_DIR)
        try:
            self.enc = Encoder(pc, mc, self.nbits, win, emb, nlayers_encoder=lay["nlayers_encoder"],
                               attention_heads=lay["attention_heads_encoder"]).to(DEVICE)
            self.dec = Decoder(pc, mc, self.nbits, win, emb, nlayers_decoder=lay["nlayers_decoder"],
                               attention_heads=lay["attention_heads_decoder"]).to(DEVICE)
        finally:
            os.chdir(cwd)
        self.enc.load_state_dict(state["encoder"])
        self.dec.load_state_dict(state["decoder"], strict=False)
        self.enc.eval()
        self.dec.eval()
        print(f"[timbre] loaded {ckpt.name} ({self.nbits}-bit payload)")

    def _key(self, msg):
        """Bits in {0,1}, shape [nbits]: the 16-bit message, extended deterministically."""
        bits = msg.view(-1).long()
        if len(bits) >= self.nbits:
            return bits[: self.nbits].float()
        seed = int("".join(map(str, bits.tolist())), 2)
        extra = torch.randint(0, 2, (self.nbits - len(bits),),
                              generator=torch.Generator().manual_seed(seed))
        return torch.cat([bits, extra]).float()

    @torch.no_grad()
    def embed(self, x, msg):
        T = x.shape[-1]
        x22 = torchaudio.functional.resample(x.view(1, 1, -1).float(), SR, TIMBRE_SR)
        key = (self._key(msg) * 2 - 1).view(1, 1, -1).to(DEVICE)
        y22, _ = self.enc.test_forward(x22.to(DEVICE), key)
        y = torchaudio.functional.resample(y22.cpu().view(1, 1, -1), TIMBRE_SR, SR)
        y = y[..., :T]
        if y.shape[-1] < T:  # resampling round trip can lose a sample
            y = torch.nn.functional.pad(y, (0, T - y.shape[-1]))
        return y

    @torch.no_grad()
    def detect(self, y, msg):
        y22 = torchaudio.functional.resample(y.view(1, 1, -1).float(), SR, TIMBRE_SR)
        out = self.dec.test_forward(y22.to(DEVICE)).view(-1).cpu()
        acc = float(((out >= 0).float() == self._key(msg)).float().mean())
        return acc, acc, None


def _expand_bits(msg, nbits):
    """The harness's 16-bit message as `nbits` bits in {0,1}: the 16 bits, then bits from an
    RNG seeded by the message (so each clip has its own fixed, reproducible key)."""
    bits = msg.view(-1).long().cpu()
    if len(bits) >= nbits:
        return bits[:nbits].numpy().astype(int)
    seed = int("".join(map(str, bits.tolist())), 2)
    extra = torch.randint(0, 2, (nbits - len(bits),), generator=torch.Generator().manual_seed(seed))
    return torch.cat([bits, extra]).numpy().astype(int)


class SilentCipherMethod:
    """SilentCipher (Singh et al., INTERSPEECH 2024), `pip install silentcipher`.

    The public 16 kHz model (weights are fetched from the Hugging Face hub "sony/silentcipher"
    on first use) carries a payload of (message_len - 1) 2-bit symbols, i.e. 40 bits = 5 bytes
    for the released configs. Score = bit accuracy of the decoded payload; 0 if decoding
    fails. Decoding searches over phase shifts (phase_shift_decoding=True), as SilentCipher
    recommends for audio that may be shifted or cropped."""

    name = "silentcipher"

    def __init__(self, model_type="16k", phase_shift=True):
        import silentcipher

        self.model = silentcipher.get_model(model_type=model_type, device=DEVICE)
        self.sdr = self.model.config.message_sdr
        self.nbits = 2 * (self.model.config.message_len - 1)
        self.nbytes = self.nbits // 8
        self.nbits = 8 * self.nbytes
        self.phase_shift = phase_shift
        print(f"[silentcipher] {model_type} model, {self.nbits}-bit payload, SDR {self.sdr} dB")

    def _bytes(self, msg):
        b = _expand_bits(msg, self.nbits)
        return [int("".join(map(str, b[i * 8:(i + 1) * 8])), 2) for i in range(self.nbytes)]

    def embed(self, x, msg):
        y, _ = self.model.encode_wav(x.view(-1).numpy().astype(np.float32), SR, self._bytes(msg),
                                     message_sdr=self.sdr, calc_sdr=False)
        y = torch.tensor(np.asarray(y), dtype=torch.float32).view(1, 1, -1)
        T = x.shape[-1]
        return torch.nn.functional.pad(y, (0, max(0, T - y.shape[-1])))[..., :T]

    def detect(self, y, msg):
        r = self.model.decode_wav(y.view(-1).numpy().astype(np.float32), SR, self.phase_shift)
        if not r.get("status") or not r.get("messages"):
            return 0.0, 0.0, None
        dec = r["messages"][0]
        if len(dec) != self.nbytes:
            return 0.0, 0.0, None
        dec_bits = np.array([int(c) for v in dec for c in f"{int(v):08b}"])
        acc = float((dec_bits == _expand_bits(msg, self.nbits)).mean())
        return acc, acc, None


class AudiowmarkMethod:
    """audiowmark (Westerfeld; classical patchwork watermark), via its command-line tool.

    Embeds a 128-bit payload (or a 12/16/20-bit one with --short) at strength `strength`.
    The tool does not resample and its band layout is defined for 44.1/48 kHz audio, so the
    16 kHz clip is upsampled to `sr` for embedding and detection and back to 16 kHz.
    Score = best bit accuracy over the payload patterns `audiowmark get` reports; 0 if it
    finds none."""

    name = "audiowmark"

    def __init__(self, binary="audiowmark", strength=10.0, short=0, sr=44100):
        import shutil
        import subprocess
        import tempfile

        self.sp, self.tmp = subprocess, tempfile.mkdtemp(prefix="awm_")
        self.bin = shutil.which(binary) or binary
        self.strength, self.short, self.sr = strength, int(short), int(sr)
        self.nbits = self.short or 128
        try:
            out = self.sp.run([self.bin, "--version"], capture_output=True, text=True)
        except FileNotFoundError:
            raise SystemExit(f"audiowmark binary not found ({binary}). Install it (e.g. "
                             "`apt install audiowmark`, or build from "
                             "https://github.com/swesterfeld/audiowmark) or pass --audiowmark_bin")
        print(f"[audiowmark] {out.stdout.strip() or out.stderr.strip()} | payload {self.nbits} bits, "
              f"strength {strength}, {self.sr} Hz")

    def _opts(self):
        return ["--short", str(self.short)] if self.short else []

    def _write(self, x, path):
        from scipy.io import wavfile
        z = torchaudio.functional.resample(x.view(1, -1).float(), SR, self.sr).view(-1).numpy()
        wavfile.write(path, self.sr, (np.clip(z, -1, 1) * 32767).astype(np.int16))

    def _hex(self, msg):
        b = _expand_bits(msg, self.nbits)
        return "".join(f"{int(''.join(map(str, b[i:i + 4])), 2):x}" for i in range(0, self.nbits, 4))

    def embed(self, x, msg):
        from scipy.io import wavfile
        src, dst = os.path.join(self.tmp, "in.wav"), os.path.join(self.tmp, "out.wav")
        self._write(x, src)
        r = self.sp.run([self.bin, "add", *self._opts(), "--strength", str(self.strength),
                         src, dst, self._hex(msg)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"audiowmark add failed: {r.stderr.strip()}")
        sr, z = wavfile.read(dst)
        z = torch.tensor(z.astype(np.float32) / 32768.0).view(1, -1)
        y = torchaudio.functional.resample(z, sr, SR).view(1, 1, -1)
        T = x.shape[-1]
        return torch.nn.functional.pad(y, (0, max(0, T - y.shape[-1])))[..., :T]

    def detect(self, y, msg):
        path = os.path.join(self.tmp, "det.wav")
        self._write(y, path)
        r = self.sp.run([self.bin, "get", *self._opts(), path], capture_output=True, text=True)
        want = self._hex(msg)
        best = 0.0
        for line in r.stdout.splitlines():
            f = line.split()
            # "pattern  0:05 0123456789abcdef0011223344556677 1.358 0.059 A"
            if len(f) >= 3 and f[0] == "pattern" and len(f[2]) == len(want):
                try:
                    got = bin(int(f[2], 16))[2:].zfill(self.nbits)
                except ValueError:
                    continue
                exp = bin(int(want, 16))[2:].zfill(self.nbits)
                best = max(best, float(np.mean([a == b for a, b in zip(got, exp)])))
        return best, best, None


_SOFT_FORWARD_OK = None  # set on first call: does det.forward reproduce detect_watermark's prob?


@torch.no_grad()
def _detect_soft(det, y):
    """AudioSeal detection returning (prob, soft message bits in (0,1)) on CPU.

    detect_watermark only returns hard bits, so the soft bits come from det(y, sr), which
    returns (frame probs [B,2,T], sigmoid message [B,nbits]). The prob is
    detect_watermark's (fraction of frames > 0.5). On the first call both paths are
    compared. If they agree, later calls use one forward pass. Otherwise both are run."""
    global _SOFT_FORWARD_OK
    result, soft = det(y, SR)
    soft = soft.detach().float().view(-1).cpu()
    p_fwd = float((result[:, 1, :] > 0.5).float().mean())
    if _SOFT_FORWARD_OK:
        return p_fwd, soft
    p, _ = det.detect_watermark(y, SR)
    p = float(p)
    if _SOFT_FORWARD_OK is None:
        _SOFT_FORWARD_OK = abs(p - p_fwd) < 1e-6
        print(f"[detect_soft] forward pass matches detect_watermark: {_SOFT_FORWARD_OK}")
    return p, soft


def _bitacc(m, msg):
    if m is None or msg is None:
        return float("nan")
    m = torch.as_tensor(m).detach().cpu().float().view(-1)
    return float((m.round() == msg.view(-1).float()).float().mean())


def make_method(name, n_bands, timbre_ckpt=None, args=None):
    if name == "frela":
        return FreLaMethod(n_bands=n_bands)
    if name == "audioseal":
        return AudioSealMethod()
    if name == "wavmark":
        return WavMarkMethod()
    if name == "timbre":
        return TimbreMethod(ckpt=timbre_ckpt)
    if name == "silentcipher":
        return SilentCipherMethod(model_type=getattr(args, "sc_model", "16k"),
                                  phase_shift=not getattr(args, "sc_no_phase_shift", False))
    if name == "audiowmark":
        return AudiowmarkMethod(binary=getattr(args, "audiowmark_bin", "audiowmark"),
                                strength=getattr(args, "aw_strength", 10.0),
                                short=getattr(args, "aw_short", 0), sr=getattr(args, "aw_sr", 44100))
    raise SystemExit(f"Unknown method {name}")


# ------------------------------------------------------------------------- metrics
def threshold_at_fpr(clean_scores, fpr):
    """Smallest threshold with empirical FPR <= target on clean audio (decision: score > thr)."""
    s = np.sort(np.asarray(clean_scores))[::-1]
    k = int(np.floor(fpr * len(s)))  # number of clean clips allowed above threshold
    return float(s[k]) if k < len(s) else float(s[-1])


# Thresholds to use instead of calibrating on the merged scores, per method and FPR
# (set by --thresholds). Needed when one run has too few clean clips to calibrate a
# method whose score is discrete, e.g. Timbre's 30-bit accuracy moves in steps of 1/30.
FIXED_THRESHOLDS = {}


def summarize(df, fprs):
    rows, thresholds = [], {}
    for method, dm in df.groupby("method", sort=False):
        clean = dm[(dm.attack == "None") & (dm.label == 0)].score.values
        thr = {f: threshold_at_fpr(clean, f) for f in fprs}
        fixed = FIXED_THRESHOLDS.get(method, {})
        thr = {f: float(fixed.get(str(f), t)) for f, t in thr.items()}
        if fixed:
            print(f"[summarize] {method}: thresholds from --thresholds {thr}")
        thresholds[method] = {str(f): t for f, t in thr.items()}
        for attack, da in dm.groupby("attack", sort=False):
            pos = da[da.label == 1].score.values
            neg = da[da.label == 0].score.values
            r = {"method": method, "attack": attack, "n": len(pos)}
            for f, t in thr.items():
                tag = f"{f * 100:g}%"
                r[f"TPR@{tag}FPR"] = float((pos > t).mean())
                r[f"FPR_attacked@{tag}"] = float((neg > t).mean())
                # threshold re-calibrated on clean audio passed through the SAME attack:
                # what a defender gets after detecting the channel (e.g. "this went through
                # a codec"); removes false positives caused by the attack itself
                if len(neg):
                    r[f"TPR_attcal@{tag}"] = float((pos > threshold_at_fpr(neg, f)).mean())
            r["TPR@0.5"] = float((pos >= 0.5).mean())
            r["FPR@0.5"] = float((neg >= 0.5).mean())
            r["AUC"] = float(roc_auc_score([1] * len(pos) + [0] * len(neg),
                                           np.r_[pos, neg])) if len(neg) else float("nan")
            ba = da[da.label == 1].bitacc.values.astype(float)
            r["BitAcc"] = float(np.nanmean(ba)) if np.isfinite(ba).any() else float("nan")
            rows.append(r)
    return pd.DataFrame(rows), thresholds


# Attacks the learned combiner may see in training. Every other attack (White, Pink,
# Speed(1.2x), Smooth, Pitch, filters, ...) is unseen. EnCodec is included because codec
# artefacts on CLEAN audio are the main source of false positives.
COMB_TRAIN_ATTACKS = ["None", "Noise", "Speed(0.8x)", "Echo", "EnCodec"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _json_matrix(col):
    return np.array([json.loads(v) for v in col], dtype=float)


def add_frela_combiners(df, train_attacks=COMB_TRAIN_ATTACKS, n_folds=2, seed=0):
    """Append derived FreLa methods that replace the max-pool with a better score:

      <m>_stouffer  sum of per-band logits, z-scored on clean audio (no training)
      <m>_bits      mean soft-bit correlation with the key across bands + full band
                    (needs the bit_corr column; under H0 it is centred at 0)
      <m>_lr        logistic regression on band logits (+ full-band logit, + bit_corr)

    Everything is cross-fitted by CLIP: the clips are split into n_folds groups. For each
    group, the z-score statistics and the LR are fitted on the other groups and then
    used to score this group. Every clip therefore gets an out-of-fold score, and n is
    the same as for the other methods. The LR trains only on `train_attacks`. Derived
    scores are not probabilities, so ignore their TPR@0.5 / FPR@0.5 columns.
    """
    base = df[df.method.str.startswith("frela") & df.band_scores.notna()]
    out = [df]
    for mname, dm in base.groupby("method", sort=False):
        dm = dm.reset_index(drop=True)
        L = _logit(_json_matrix(dm.band_scores))
        if "full_score" in dm and dm.full_score.notna().all():
            L = np.c_[L, _logit(dm.full_score.values)]
        has_bits = "bit_corr" in dm and dm.bit_corr.notna().all()
        C = _json_matrix(dm.bit_corr) if has_bits else None
        X = np.hstack([L, np.sort(L, 1), _logit(dm.score.values)[:, None]]
                      + ([C, np.sort(C, 1)] if has_bits else []))

        clips = dm["clip"].unique()
        perm = np.random.default_rng(seed).permutation(len(clips))
        fold = dm["clip"].map(dict(zip(clips, perm % n_folds))).values
        clean = ((dm.attack == "None") & (dm.label == 0)).values
        trainable = dm.attack.isin(train_attacks).values
        y = dm.label.values
        z, lr = np.zeros(len(dm)), np.zeros(len(dm))
        for k in range(n_folds):
            tr, te = fold != k, fold == k
            mu, sd = L[tr & clean].mean(0), L[tr & clean].std(0) + 1e-6
            z[te] = ((L[te] - mu) / sd).sum(1) / np.sqrt(L.shape[1])
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            clf.fit(X[tr & trainable], y[tr & trainable])
            lr[te] = clf.decision_function(X[te])

        def derived(tag, s):
            d = dm.copy()
            d["method"], d["score"], d["band_scores"] = f"{mname}_{tag}", s, None
            return d

        out += [derived("stouffer", z), derived("lr", lr)]
        if has_bits:
            out.append(derived("bits", C.mean(1)))
        print(f"[combiners] {mname}: {X.shape[1]} features, bit_corr={'yes' if has_bits else 'no'}, "
              f"full_score={'yes' if L.shape[1] > len(json.loads(dm.band_scores[0])) else 'no'}")
    return pd.concat(out, ignore_index=True)


def tamper_table(df, thresholds, fpr):
    """FreLa only: flag = any band score <= tau (paper Eq. 5-6), tau = calibrated global tau."""
    rows = []
    for method, dm in df[df.band_scores.notna()].groupby("method", sort=False):
        tau = thresholds[method][str(fpr)]
        dp = dm[dm.label == 1]
        for attack, da in dp.groupby("attack", sort=False):
            bands = np.array([json.loads(b) for b in da.band_scores])
            det = bands > tau
            flagged = det.sum(1) < bands.shape[1]
            rows.append({"method": method, "attack": attack, "tau": tau,
                         "flag_rate": float(flagged.mean()),
                         "mean_bands_detected": float(det.sum(1).mean()),
                         **{f"band{i}_det": float(det[:, i].mean())
                            for i in range(bands.shape[1])}})
    t = pd.DataFrame(rows)
    if len(t):
        # On the unattacked row the flag rate is the FALSE-ALARM rate; elsewhere it is the TDR.
        t["role"] = np.where(t.attack == "None", "false_alarm", "TDR")
    return t


HP_SWEEP = [500, 1000, 1500, 2000, 3000, 4000]  # Hz; "Highpass" (5 kHz) is always run
DERIVED = ("_lr", "_stouffer", "_bits")


def _cutoff(attack):
    """High-pass cutoff in Hz for the sweep table, or None if `attack` is not part of it."""
    if attack == "None":
        return 0
    if attack == "Highpass":
        return 5000
    if attack.startswith("HP") and attack[2:].isdigit():
        return int(attack[2:])
    return None


def quality_table(qdf):
    """Mean STOI / PESQ / SI-SNR per (source, attack). source=clean: what the attack does to
    unwatermarked speech. source=<method>, attack=None: watermark imperceptibility."""
    g = qdf.groupby(["source", "attack"], sort=False)
    t = g[["stoi", "pesq", "si_snr"]].mean()
    t["n_pesq"] = g.pesq.count()
    return t.reset_index()


def paper_tables(t6, qdf, out, fpr, main_frela=None):
    """table_main: baselines vs FreLa (max-pooled and the main combiner) for every attack,
    with the attack's effect on speech quality. table_hp_sweep: the same along the
    high-pass cutoff. table_quality: raw quality numbers."""
    tag = f"{fpr * 100:g}%"
    methods = list(t6.method.unique())
    frela = [m for m in methods if m.startswith("frela") and not m.endswith(DERIVED)]
    if main_frela is None and frela:
        main_frela = f"{frela[0]}_lr" if f"{frela[0]}_lr" in methods else frela[0]
    if main_frela and main_frela not in methods:
        print(f"[paper_tables] --main_frela {main_frela} not found; using {frela[:1]}")
        main_frela = frela[0] if frela else None
    show = [m for m in methods if not m.startswith("frela")] + frela
    if main_frela and main_frela not in show:
        show.append(main_frela)
    print(f"[paper_tables] methods: {show} (main FreLa score: {main_frela})")

    qt = quality_table(qdf) if qdf is not None and len(qdf) else None
    clean_q = (qt[qt.source == "clean"].set_index("attack")[["stoi", "pesq", "si_snr"]]
               if qt is not None else None)
    cols = [f"TPR@{tag}FPR", f"FPR_attacked@{tag}", f"TPR_attcal@{tag}", "AUC"]
    cols = [c for c in cols if c in t6]
    sub = t6[t6.method.isin(show)]
    wide = sub.pivot(index="attack", columns="method", values=cols)
    wide.columns = [f"{m}:{c}" for c, m in wide.columns]
    wide = wide[[f"{m}:{c}" for m in show for c in cols]]
    wide = wide.loc[[a for a in t6.attack.drop_duplicates() if a in wide.index]]
    if clean_q is not None:
        wide = clean_q.rename(columns=lambda c: f"clean_{c}").join(wide, how="right")
    wide = wide.reset_index()
    wide.to_csv(out / "table_main.csv", index=False)
    _write_md(wide, out / "table_main.md")

    sw = wide[wide.attack.map(_cutoff).notna()].copy()
    if len(sw) > 2:
        sw.insert(1, "cutoff_Hz", sw.attack.map(_cutoff).astype(int))
        sw = sw.sort_values("cutoff_Hz")
        keep = ["attack", "cutoff_Hz"] + [c for c in sw if c.startswith("clean_")] + \
               [c for c in sw if c.endswith((f":TPR@{tag}FPR", ":AUC", f":FPR_attacked@{tag}"))]
        sw = sw[keep]
        sw.to_csv(out / "table_hp_sweep.csv", index=False)
        _write_md(sw, out / "table_hp_sweep.md")
        print(sw.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if qt is not None:
        qt.to_csv(out / "table_quality.csv", index=False)
        _write_md(qt, out / "table_quality.md")


def _write_md(t, path):
    try:
        path.write_text(t.to_markdown(index=False, floatfmt=".3f"))
    except ImportError:  # tabulate not installed
        path.write_text(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder of .wav/.flac (searched recursively)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_sec", type=float, default=10.0)
    ap.add_argument("--methods", nargs="+", default=["frela", "audioseal"])
    ap.add_argument("--n_bands", type=int, default=4)
    ap.add_argument("--fprs", nargs="+", type=float, default=[0.01, 0.001])
    ap.add_argument("--ai", action="store_true", help="also run Demucs and FreeVC (slow)")
    ap.add_argument("--legacy_smooth", action="store_true")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--no_combiners", action="store_true",
                    help="skip the derived FreLa scores (_stouffer, _bits, _lr)")
    ap.add_argument("--comb_train_attacks", nargs="+", default=COMB_TRAIN_ATTACKS,
                    help="attacks the learned FreLa combiner may train on")
    ap.add_argument("--hp_sweep", nargs="*", type=float, default=HP_SWEEP,
                    help="high-pass cutoffs (Hz) added as attacks HP<f>; pass --hp_sweep "
                         "with no values to turn the sweep off")
    ap.add_argument("--no_quality", dest="quality", action="store_false",
                    help="skip STOI/PESQ/SI-SNR (needs the pesq and pystoi packages)")
    ap.add_argument("--main_frela", default=None,
                    help="FreLa score used in table_main / table_hp_sweep "
                         "(default: <frela>_lr if present, else the max-pooled score)")
    ap.add_argument("--suite", choices=SUITES, default="standard",
                    help="standard: the Table 6 transformations; bands: only band removal "
                         "(Stop<band> for each band + the band-aware adaptive attacker); "
                         "all: both")
    ap.add_argument("--noise_sweep", nargs="+", type=float, default=NOISE_SWEEP,
                    help="SNRs (dB) of the white-noise attacks WN<snr> in suite noise")
    ap.add_argument("--stop_grid", type=int, default=None,
                    help="number of equal bands the Stop<band> attacks remove (default: --n_bands). "
                         "Use 4 to remove the same 2 kHz bands for every --n_bands")
    ap.add_argument("--adaptive_k", nargs="*", type=int, default=[1, 2, 3],
                    help="numbers of bands the adaptive attacker removes (suite bands/all)")
    ap.add_argument("--from_scores", nargs="+", metavar="CSV",
                    help="skip running; rebuild tables from one or more scores.csv files "
                         "(e.g. merge the FreLa/AudioSeal and WavMark runs)")
    ap.add_argument("--timbre_ckpt", default=None,
                    help="Timbre checkpoint (.pth.tar); default: the 30-bit 2023-02-14 model "
                         "in TimbreWatermarking/watermarking_model/results/ckpt/pth/")
    ap.add_argument("--thresholds", default=None,
                    help="thresholds.json from another run; its thresholds replace the ones "
                         "calibrated here, for the methods it lists (use with --from_scores)")
    ap.add_argument("--thresholds_methods", nargs="*", default=None,
                    help="only take these methods' thresholds from --thresholds")
    ap.add_argument("--sc_model", choices=["16k", "44.1k"], default="16k",
                    help="SilentCipher model (method silentcipher)")
    ap.add_argument("--sc_no_phase_shift", action="store_true",
                    help="SilentCipher: decode without the phase-shift search (faster)")
    ap.add_argument("--audiowmark_bin", default="audiowmark", help="path to the audiowmark binary")
    ap.add_argument("--aw_strength", type=float, default=10.0, help="audiowmark --strength")
    ap.add_argument("--aw_short", type=int, choices=[0, 12, 16, 20], default=0,
                    help="audiowmark short-payload mode (bits); 0 = default 128-bit payload")
    ap.add_argument("--aw_sr", type=int, default=44100,
                    help="sample rate audiowmark embeds/detects at (16 kHz clips are resampled)")
    args = ap.parse_args()

    if args.thresholds:
        t = json.load(open(args.thresholds))
        FIXED_THRESHOLDS.update({m: v for m, v in t.items()
                                 if args.thresholds_methods is None or m in args.thresholds_methods})
    if args.from_scores:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        # keep_default_na=False: otherwise pandas reads the attack name "None" as NaN
        df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                        for f in args.from_scores], ignore_index=True)
        df["band_scores"] = df.band_scores.where(df.band_scores.notna(), None)
        # runs of different suites on the same clips both contain the "None" rows
        df = df.drop_duplicates(["method", "clip", "attack", "label"])
        # drop clips cut off mid-run (fewer rows than the complete ones)
        size = df.groupby(["method", "clip"]).size()
        full = size[size == size.groupby(level=0).transform("max")].index
        df = df.set_index(["method", "clip"]).loc[full].reset_index()
        print(df.groupby("method")["clip"].nunique().to_string())
        qfiles = [Path(f).with_name("quality.csv") for f in args.from_scores]
        qfiles = [f for f in qfiles if f.exists()]
        qdf = (pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in qfiles],
                         ignore_index=True).drop_duplicates(["source", "clip", "attack"])
               if qfiles else None)
        efiles = [Path(f).with_name("energy.csv") for f in args.from_scores]
        efiles = [f for f in efiles if f.exists()]
        edf = (pd.concat([pd.read_csv(f) for f in efiles], ignore_index=True)
               .drop_duplicates(["method", "clip"]) if efiles else None)
        write_tables(df, args.fprs, out, not args.no_combiners, args.comb_train_attacks,
                     qdf, args.main_frela, edf)
        return

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(args.data, args.n, args.seed, args.max_sec)
    print(f"{len(clips)} clips, device={DEVICE}, bands={band_edges(args.n_bands)}")
    attacks = Attacks(use_ai=args.ai, legacy_smooth=args.legacy_smooth,
                      hp_sweep=args.hp_sweep if args.suite != "bands" else (),
                      suite=args.suite, n_bands=args.stop_grid or args.n_bands,
                      noise_sweep=args.noise_sweep)

    records, qrecords, erecords = [], [], []
    adaptive_k = args.adaptive_k if args.suite in ("bands", "all") else []

    def record(method, cid, attack, label, res, removed=None):
        score, bitacc, bands, *extra = res
        extra = extra[0] if extra else {}
        records.append({"method": method.name, "clip": cid, "attack": attack,
                        "label": label, "score": score,
                        "bitacc": bitacc if label == 1 else float("nan"),
                        "band_scores": json.dumps(bands) if bands else None,
                        "full_score": extra.get("full_score"),
                        "bit_corr": (json.dumps([round(c, 5) for c in extra["bit_corr"]])
                                     if "bit_corr" in extra else None),
                        "removed": json.dumps(list(removed)) if removed is not None else None})

    for mi, mname in enumerate(args.methods):
        method = make_method(mname, args.n_bands, timbre_ckpt=args.timbre_ckpt, args=args)
        nbits = 16  # AudioSeal 16-bit; WavMark: 16-bit payload + its own 16-bit sync pattern
        for i, (cid, x) in enumerate(clips):
            msg = torch.randint(0, 2, (1, nbits), generator=torch.Generator().manual_seed(i))
            wm = method.embed(x, msg)[..., : x.shape[-1]]
            # where in the spectrum this method puts its watermark (residual energy per band)
            erecords.append({"method": method.name, "clip": cid,
                             **{f"band{k}": e for k, e in
                                enumerate(band_energy(x, wm, args.n_bands))}})
            if args.quality:  # imperceptibility of this method's watermark
                qrecords.append({"source": method.name, "clip": cid, "attack": "None",
                                 **quality(x, wm)})
            for label, sig in ((1, wm), (0, x)):
                for attack, y in attacks(sig, seed=args.seed * 100003 + i).items():
                    if args.quality and label == 0 and mi == 0 and attack != "None":
                        # damage the attack does to clean speech (same for every method)
                        qrecords.append({"source": "clean", "clip": cid, "attack": attack,
                                         **quality(x, y)})
                    record(method, cid, attack, label, method.detect(y.float(), msg))
                for k in adaptive_k:
                    res, y, removed = adaptive_band_attack(method, sig, msg, k, args.n_bands)
                    record(method, cid, f"Adaptive-k{k}", label, res, removed)
                    if args.quality and label == 1:
                        # damage the attacker had to do to this method's watermarked audio
                        qrecords.append({"source": f"{method.name}:attacked", "clip": cid,
                                         "attack": f"Adaptive-k{k}", **quality(sig, y)})
            if (i + 1) % 25 == 0:
                print(f"[{method.name}] {i + 1}/{len(clips)}")
                pd.DataFrame(records).to_csv(out / "scores.csv", index=False)
                pd.DataFrame(erecords).to_csv(out / "energy.csv", index=False)
                if qrecords:
                    pd.DataFrame(qrecords).to_csv(out / "quality.csv", index=False)

    df = pd.DataFrame(records)
    df.to_csv(out / "scores.csv", index=False)
    edf = pd.DataFrame(erecords)
    edf.to_csv(out / "energy.csv", index=False)
    qdf = pd.DataFrame(qrecords) if qrecords else None
    if qdf is not None:
        qdf.to_csv(out / "quality.csv", index=False)
    write_tables(df, args.fprs, out, not args.no_combiners, args.comb_train_attacks,
                 qdf, args.main_frela, edf)


def _is_band_attack(a):
    return a.startswith(("Stop", "Adaptive-k"))


def band_tables(df, t6, qdf, edf, out, fpr):
    """table_bands: TPR / AUC under single-band removal and the band-aware adaptive
    attacker, with the speech-quality cost of each attack. table_energy: where each
    method puts its watermark (residual energy share per band)."""
    tag = f"{fpr * 100:g}%"
    rows = t6[t6.attack.map(_is_band_attack)]
    if len(rows):
        tb = rows.pivot(index="attack", columns="method",
                        values=[f"TPR@{tag}FPR", "AUC", f"FPR_attacked@{tag}"])
        tb.columns = [f"{m}:{c}" for c, m in tb.columns]
        order = [a for a in t6.attack.drop_duplicates() if _is_band_attack(a)]
        tb = tb.loc[order]
        if qdf is not None and len(qdf):
            qt = quality_table(qdf)
            # Stop<band>: cost on clean speech. Adaptive-k: cost on each method's audio.
            cq = qt[qt.source == "clean"].set_index("attack")[["stoi", "pesq", "si_snr"]]
            tb = cq.rename(columns=lambda c: f"clean_{c}").join(tb, how="right")
            for src, g in qt[qt.source.str.endswith(":attacked")].groupby("source"):
                m = src.split(":")[0]
                tb = tb.join(g.set_index("attack")[["stoi", "pesq", "si_snr"]]
                             .rename(columns=lambda c: f"{m}:attacked_{c}"))
        # which bands the adaptive attacker removed most often, per method
        if "removed" in df:
            ad = df[df.attack.str.startswith("Adaptive-k") & (df.label == 1)
                    & df.removed.notna()]
            for (m, a), g in ad.groupby(["method", "attack"]):
                top = g.removed.value_counts(normalize=True)
                tb.loc[a, f"{m}:top_removed"] = f"{top.index[0]} ({top.iloc[0]:.0%})"
        tb = tb.reset_index().rename(columns={"index": "attack"})
        tb.to_csv(out / "table_bands.csv", index=False)
        _write_md(tb, out / "table_bands.md")
        print(tb.to_string(index=False))
    if edf is not None and len(edf):
        bcols = [c for c in edf if c.startswith("band")]
        te = edf.groupby("method", sort=False)[bcols].agg(["mean", "std"])
        te.columns = [f"{b}_{s}" for b, s in te.columns]
        te.insert(0, "n", edf.groupby("method", sort=False).size())
        te = te.reset_index()
        te.to_csv(out / "table_energy.csv", index=False)
        _write_md(te, out / "table_energy.md")
        print(te.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def write_tables(df, fprs, out, combiners=True, train_attacks=COMB_TRAIN_ATTACKS,
                 qdf=None, main_frela=None, edf=None):
    if combiners:
        df = add_frela_combiners(df, train_attacks)
    t6, thr = summarize(df, fprs)
    band_tables(df, t6, qdf, edf, out, fprs[0])
    paper_tables(t6[~t6.attack.map(_is_band_attack)], qdf, out, fprs[0], main_frela)
    t6.to_csv(out / "table6.csv", index=False)
    _write_md(t6, out / "table6.md")
    (out / "thresholds.json").write_text(json.dumps(thr, indent=2))
    t7 = tamper_table(df, thr, fprs[0])
    t7.to_csv(out / "table7.csv", index=False)
    _write_md(t7, out / "table7.md")
    print(t6.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(t7.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
