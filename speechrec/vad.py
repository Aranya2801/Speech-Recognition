"""Small energy-based voice activity detection.

FSDD clips have uneven leading/trailing silence, so they get trimmed before
being stitched into longer utterances. The same frame energies are used to
measure speech power when mixing noise at a given SNR.
"""
from __future__ import annotations

import numpy as np


def frame_energy_db(x: np.ndarray, frame: int = 200, hop: int = 80) -> np.ndarray:
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    power = np.mean(x[idx] ** 2, axis=1)
    return 10.0 * np.log10(power + 1e-12)


def speech_mask(x: np.ndarray, top_db: float = 35.0, frame: int = 200, hop: int = 80) -> np.ndarray:
    """Per-frame boolean mask: True where energy is within top_db of the loudest frame."""
    e = frame_energy_db(x, frame, hop)
    return e > (e.max() - top_db)


def trim(x: np.ndarray, sr: int = 8000, top_db: float = 35.0, pad_ms: float = 20.0) -> np.ndarray:
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    mask = speech_mask(x, top_db, frame, hop)
    if not mask.any():
        return x
    first = int(np.argmax(mask))
    last = len(mask) - 1 - int(np.argmax(mask[::-1]))
    pad = int(pad_ms * sr / 1000)
    start = max(0, first * hop - pad)
    end = min(len(x), last * hop + frame + pad)
    return x[start:end]


def active_power(x: np.ndarray, sr: int = 8000, top_db: float = 35.0) -> float:
    """Mean power over frames that contain speech (ignores the silent gaps)."""
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < frame:
        return float(np.mean(x**2) + 1e-12)
    mask = speech_mask(x, top_db, frame, hop)
    n = len(mask)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx][mask]
    return float(np.mean(frames**2) + 1e-12)


def segments(x: np.ndarray, sr: int = 8000, top_db: float = 35.0, min_gap_s: float = 0.4,
             min_len_s: float = 0.15) -> list[tuple[int, int]]:
    """Split a long recording into speech regions (sample ranges)."""
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    mask = speech_mask(x, top_db, frame, hop)
    regions, start, silent = [], None, 0
    max_silent = int(min_gap_s / 0.010)
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start = i
            silent = 0
        elif start is not None:
            silent += 1
            if silent > max_silent:
                regions.append((start, i - silent))
                start, silent = None, 0
    if start is not None:
        regions.append((start, len(mask) - 1 - silent))
    out = []
    for a, b in regions:
        s, e = a * hop, min(len(x), b * hop + frame)
        if (e - s) / sr >= min_len_s:
            out.append((max(0, s - int(0.1 * sr)), min(len(x), e + int(0.1 * sr))))
    return out
