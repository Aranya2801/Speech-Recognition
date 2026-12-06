"""Corruptions used for training augmentation and for the test conditions.

Training only ever sees white and pink noise (plus speed perturbation and
SpecAugment). Babble and reverberation are kept out of training so the
evaluation can say something about noise types the model has not met.
"""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from . import SAMPLE_RATE
from .vad import active_power

TRAIN_NOISES = ("white", "pink")
TEST_NOISES = ("white", "pink", "babble")


def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    """1/f noise made by shaping white noise in the frequency domain."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    spec /= np.sqrt(f)
    x = np.fft.irfft(spec, n=n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def babble(n: int, rng: np.random.Generator, bank, exclude_speaker: str | None = None, talkers: int = 6) -> np.ndarray:
    """Several talkers speaking digits over each other."""
    out = np.zeros(n, np.float32)
    for _ in range(talkers):
        stream = []
        total = int(rng.integers(0, SAMPLE_RATE // 4))
        stream.append(np.zeros(total, np.float32))
        while total < n:
            x = bank.random_clip(rng, exclude_speaker)
            x = x / (np.sqrt(np.mean(x**2)) + 1e-8)
            stream.append(x)
            total += len(x)
        out += np.concatenate(stream)[:n]
    return out / (out.std() + 1e-12)


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise so that speech-active power / noise power equals snr_db."""
    ps = active_power(speech)
    pn = float(np.mean(noise**2) + 1e-12)
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    y = speech + scale * noise
    peak = np.abs(y).max()
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def add_noise(speech, kind: str, snr_db: float, rng, babble_bank=None, speaker=None) -> np.ndarray:
    n = len(speech)
    if kind == "white":
        noise = white(n, rng)
    elif kind == "pink":
        noise = pink(n, rng)
    elif kind == "babble":
        if babble_bank is None:
            raise ValueError("babble needs a clip bank")
        noise = babble(n, rng, babble_bank, exclude_speaker=speaker)
    else:
        raise ValueError(f"unknown noise {kind!r}")
    return mix(speech, noise, snr_db)


def synthetic_rir(rt60: float, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Exponentially decaying noise tail with a direct-path spike.

    Crude next to a measured or image-method RIR, but it gives a controllable
    RT60 without downloading anything.
    """
    length = int(rt60 * sr * 1.2) + 1
    t = np.arange(length) / sr
    decay = np.exp(-6.9078 * t / rt60)  # -60 dB at t = rt60
    h = rng.standard_normal(length) * decay
    h[: int(0.002 * sr)] = 0.0
    h[0] = 1.0
    h /= np.sqrt(np.sum(h**2))
    return h.astype(np.float32)


def reverberate(x: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    h = synthetic_rir(rt60, rng)
    y = fftconvolve(x, h)[: len(x)]
    y *= np.sqrt(np.mean(x**2) / (np.mean(y**2) + 1e-12))
    peak = np.abs(y).max()
    if peak > 0.99:
        y *= 0.99 / peak
    return y.astype(np.float32)


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Kaldi-style speed perturbation (changes tempo and pitch together)."""
    if factor == 1.0:
        return x
    up, down = 100, int(round(100 * factor))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


def spec_augment(feats: np.ndarray, rng: np.random.Generator, freq_masks: int = 2, freq_width: int = 8,
                 time_masks: int = 2, time_frac: float = 0.05) -> np.ndarray:
    """SpecAugment without time warping. Masks are filled with 0, the CMVN mean."""
    f = feats.copy()
    T, F = f.shape
    for _ in range(freq_masks):
        w = int(rng.integers(0, freq_width + 1))
        s = int(rng.integers(0, max(1, F - w)))
        f[:, s:s + w] = 0.0
    max_t = max(1, int(time_frac * T))
    for _ in range(time_masks):
        w = int(rng.integers(0, max_t + 1))
        s = int(rng.integers(0, max(1, T - w)))
        f[s:s + w, :] = 0.0
    return f
