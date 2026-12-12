"""
FreLA frequency-shifted embedding for AudioSeal (no retraining).

Problem: AudioSeal's generator puts its watermark in ~0-2 kHz, so running it on a
band-limited 2-8 kHz signal yields a watermark that the band filter then removes.

Fix: for each band k, shift the band DOWN to baseband (0-2 kHz), run the unmodified
generator there, then shift the watermark back UP to band k. Detection mirrors this:
shift each band down and run the unmodified detector, then max-pool.

Shifting is done by moving STFT bins. With n_fft=1024, hop=256, a shift of s bins is
phase-coherent across frames when s*hop/n_fft is an integer (s multiple of 4);
the 128-bin band width at 16 kHz / 4 bands satisfies this.
"""
import torch

N_FFT, HOP = 1024, 256


def _stft(x):                      # x: [B, 1, T] -> [B, F, frames]
    w = torch.hann_window(N_FFT, device=x.device)
    return torch.stft(x.squeeze(1), N_FFT, HOP, window=w, return_complex=True)


def _istft(X, length):             # [B, F, frames] -> [B, 1, T]
    w = torch.hann_window(N_FFT, device=X.device)
    return torch.istft(X, N_FFT, HOP, window=w, length=length).unsqueeze(1)


def band_edges(n_bands=4):
    n_bins = N_FFT // 2 + 1        # 513
    width = (n_bins - 1) // n_bands
    assert (width * HOP) % N_FFT == 0, "band width breaks phase coherence; change n_bands"
    return [(k * width, (k + 1) * width if k < n_bands - 1 else n_bins)
            for k in range(n_bands)]


def _to_baseband(X, lo, hi):
    Y = torch.zeros_like(X)
    Y[:, : hi - lo] = X[:, lo:hi]
    return Y


def _from_baseband(Xb, lo, hi):
    Y = torch.zeros_like(Xb)
    Y[:, lo:hi] = Xb[:, : hi - lo]
    return Y


@torch.no_grad()
def embed_shifted(generator, x, sr, message=None, n_bands=4, alpha=1.0):
    """x: [B,1,T] at 16 kHz. Returns watermarked audio and the residual."""
    T = x.shape[-1]
    X = _stft(x)
    W = torch.zeros_like(X)
    for lo, hi in band_edges(n_bands):
        base = _istft(_to_baseband(X, lo, hi), T)
        wm = generator.get_watermark(base, sr, message=message)
        W += _from_baseband(_stft(wm), lo, hi)
    residual = alpha * _istft(W, T)
    return x + residual, residual


@torch.no_grad()
def detect_shifted(detector, y, sr, n_bands=4):
    """Returns max-pooled prob, per-band probs, per-band messages."""
    T = y.shape[-1]
    Y = _stft(y)
    probs, msgs = [], []
    for lo, hi in band_edges(n_bands):
        base = _istft(_to_baseband(Y, lo, hi), T)
        p, m = detector.detect_watermark(base, sr)
        probs.append(float(p))
        msgs.append(m)
    return max(probs), probs, msgs


def residual_band_energy(residual, n_bands=4):
    """Fraction of watermark energy per band -- sanity check that upper bands are used."""
    R = _stft(residual).abs() ** 2
    e = torch.stack([R[:, lo:hi].sum() for lo, hi in band_edges(n_bands)])
    return (e / e.sum()).tolist()