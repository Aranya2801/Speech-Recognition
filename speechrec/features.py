"""Log-mel filterbank features, written out in numpy so there is no torchaudio dependency."""
from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(n_mels: int, n_fft: int, sr: int, fmin: float, fmax: float) -> np.ndarray:
    """Triangular HTK-style filters, shape (n_mels, n_fft // 2 + 1)."""
    bins = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (bins - lo) / (mid - lo)
        down = (hi - bins) / (hi - mid)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


class LogMel:
    def __init__(self, sr: int = SAMPLE_RATE, n_mels: int = 40, win_ms: float = 25.0, hop_ms: float = 10.0,
                 n_fft: int = 256, fmin: float = 20.0, fmax: float | None = None, preemph: float = 0.97):
        self.sr = sr
        self.win = int(sr * win_ms / 1000)
        self.hop = int(sr * hop_ms / 1000)
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.preemph = preemph
        self.window = np.hamming(self.win).astype(np.float32)
        self.fb = mel_filterbank(n_mels, n_fft, sr, fmin, fmax or sr / 2 - 100)

    def num_frames(self, n_samples: int) -> int:
        return 1 + max(0, n_samples - self.win) // self.hop

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """(n_samples,) -> (frames, n_mels), log-compressed and mean/variance normalised."""
        x = np.asarray(x, np.float32)
        if len(x) < self.win:
            x = np.pad(x, (0, self.win - len(x)))
        if self.preemph:
            x = np.append(x[0], x[1:] - self.preemph * x[:-1])
        n = self.num_frames(len(x))
        idx = np.arange(self.win)[None, :] + self.hop * np.arange(n)[:, None]
        frames = x[idx] * self.window
        spec = np.abs(np.fft.rfft(frames, n=self.n_fft, axis=1)) ** 2
        feats = np.log(spec @ self.fb.T + 1e-6)
        return cmvn(feats)


def cmvn(feats: np.ndarray) -> np.ndarray:
    """Per-utterance mean and variance normalisation."""
    mu = feats.mean(axis=0, keepdims=True)
    sd = feats.std(axis=0, keepdims=True) + 1e-5
    return ((feats - mu) / sd).astype(np.float32)
