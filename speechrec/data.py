"""FSDD loading, train/val/test splits and connected-digit synthesis.

FSDD only has isolated digits (6 speakers x 10 digits x 50 takes, 8 kHz).
Connected-digit utterances are built by trimming each take and joining
1-7 takes from the same speaker with random pauses, in the spirit of
TIDIGITS. Utterances are generated from a seed, so the same seed always
gives the same test set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import SAMPLE_RATE
from .vad import trim

SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
_NAME = re.compile(r"^(\d)_([a-z]+)_(\d+)\.wav$")


@dataclass(frozen=True)
class Clip:
    path: Path
    digit: int
    speaker: str
    take: int


def scan(root: str | Path) -> list[Clip]:
    root = Path(root)
    rec = root / "recordings" if (root / "recordings").is_dir() else root
    clips = []
    for p in sorted(rec.glob("*.wav")):
        m = _NAME.match(p.name)
        if m:
            clips.append(Clip(p, int(m.group(1)), m.group(2), int(m.group(3))))
    if not clips:
        raise FileNotFoundError(f"no FSDD recordings found under {root} (run scripts/fetch_fsdd.sh)")
    return clips


def load_wav(path: str | Path) -> np.ndarray:
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    x = x.astype(np.float32)
    if sr != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x


def split(clips: list[Clip], scheme: str = "standard") -> dict[str, list[Clip]]:
    """Return train/val/test clip lists.

    standard     takes 0-4 test (the split FSDD itself recommends), 5-9 val, rest train.
                 Every speaker appears in every split.
    speaker:NAME all of NAME's takes are test; takes 0-4 of the other speakers
                 are val and the rest train. NAME is never heard in training.
    """
    if scheme == "standard":
        return {
            "train": [c for c in clips if c.take >= 10],
            "val": [c for c in clips if 5 <= c.take < 10],
            "test": [c for c in clips if c.take < 5],
        }
    if scheme.startswith("speaker:"):
        held = scheme.split(":", 1)[1]
        if held not in {c.speaker for c in clips}:
            raise ValueError(f"unknown speaker {held!r}")
        rest = [c for c in clips if c.speaker != held]
        return {
            "train": [c for c in rest if c.take >= 5],
            "val": [c for c in rest if c.take < 5],
            "test": [c for c in clips if c.speaker == held],
        }
    raise ValueError(f"unknown split scheme {scheme!r}")


class ClipBank:
    """Trimmed audio for a set of clips, kept in memory (FSDD is ~10 MB)."""

    def __init__(self, clips: list[Clip]):
        self.clips = clips
        self.audio = [trim(load_wav(c.path)) for c in clips]
        self.by_speaker: dict[str, dict[int, list[int]]] = {}
        for i, c in enumerate(clips):
            self.by_speaker.setdefault(c.speaker, {}).setdefault(c.digit, []).append(i)
        self.speakers = sorted(self.by_speaker)

    def __len__(self):
        return len(self.clips)

    def random_clip(self, rng: np.random.Generator, exclude_speaker: str | None = None) -> np.ndarray:
        while True:
            i = int(rng.integers(len(self.clips)))
            if self.clips[i].speaker != exclude_speaker:
                return self.audio[i]


def synthesize(bank: ClipBank, rng: np.random.Generator, min_digits: int = 1, max_digits: int = 7,
               speaker: str | None = None, spans: list | None = None) -> tuple[np.ndarray, list[int], str]:
    """Build one connected-digit utterance. Returns (audio, digits, speaker).

    If `spans` is a list, the (start, end) time in seconds of each digit is appended to it.
    """
    if speaker is None:
        speaker = bank.speakers[int(rng.integers(len(bank.speakers)))]
    pool = bank.by_speaker[speaker]
    n = int(rng.integers(min_digits, max_digits + 1))
    digits = [int(d) for d in rng.integers(0, 10, size=n)]
    sr = SAMPLE_RATE
    parts = [np.zeros(int(rng.uniform(0.10, 0.30) * sr), np.float32)]
    for k, d in enumerate(digits):
        idx = pool[d]
        x = bank.audio[idx[int(rng.integers(len(idx)))]]
        gain = 10 ** (rng.uniform(-3, 3) / 20)  # takes were recorded at different levels
        if spans is not None:
            start = sum(len(p) for p in parts) / sr
            spans.append((start, start + len(x) / sr))
        parts.append(x * gain)
        if k < n - 1:
            parts.append(np.zeros(int(rng.uniform(0.05, 0.25) * sr), np.float32))
    parts.append(np.zeros(int(rng.uniform(0.10, 0.30) * sr), np.float32))
    audio = np.concatenate(parts).astype(np.float32)
    # a very low noise floor so the pauses are not digital silence
    audio += (rng.standard_normal(len(audio)) * 1e-4).astype(np.float32)
    peak = np.abs(audio).max()
    if peak > 0.99:
        audio *= 0.99 / peak
    return audio, digits, speaker


def fixed_set(bank: ClipBank, n: int, seed: int) -> list[tuple[np.ndarray, list[int], str]]:
    rng = np.random.default_rng(seed)
    return [synthesize(bank, rng) for _ in range(n)]
