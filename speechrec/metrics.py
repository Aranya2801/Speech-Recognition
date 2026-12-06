"""Edit-distance scoring with substitution / deletion / insertion counts."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def align(ref, hyp) -> list[tuple]:
    """Minimum edit alignment as a list of (op, ref_token, hyp_token).

    op is "=", "S", "D" or "I". On ties substitutions win, as in sclite.
    """
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
            cost[i][j] = min(diag, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def align_counts(ref, hyp) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions)."""
    ops = [op for op, _, _ in align(ref, hyp)]
    return ops.count("S"), ops.count("D"), ops.count("I")


@dataclass
class ErrorStats:
    words: int = 0
    sub: int = 0
    dele: int = 0
    ins: int = 0
    utts: int = 0
    utt_errors: int = 0
    examples: list = field(default_factory=list)
    per_utt: list = field(default_factory=list)  # (errors, ref length) for bootstrapping
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((10, 10), dtype=np.int64))

    def add(self, ref, hyp, keep_example: bool = False):
        ops = align(ref, hyp)
        s = sum(op == "S" for op, _, _ in ops)
        d = sum(op == "D" for op, _, _ in ops)
        i = sum(op == "I" for op, _, _ in ops)
        for op, r, h in ops:
            if op in "=S" and 0 <= r < 10 and 0 <= h < 10:
                self.confusion[r, h] += 1
        self.words += len(ref)
        self.sub += s
        self.dele += d
        self.ins += i
        self.utts += 1
        self.per_utt.append((s + d + i, len(ref)))
        if s + d + i:
            self.utt_errors += 1
            if keep_example and len(self.examples) < 20:
                self.examples.append({"ref": "".join(map(str, ref)), "hyp": "".join(map(str, hyp))})

    @property
    def wer(self) -> float:
        return (self.sub + self.dele + self.ins) / max(1, self.words)

    @property
    def ser(self) -> float:
        return self.utt_errors / max(1, self.utts)

    def wer_ci(self, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
        """95% bootstrap interval for WER, resampling whole utterances."""
        if not self.per_utt:
            return (0.0, 0.0)
        arr = np.array(self.per_utt, dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        e, w = arr[idx, 0].sum(1), arr[idx, 1].sum(1)
        boot = e / np.maximum(w, 1)
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    def as_dict(self) -> dict:
        lo, hi = self.wer_ci()
        return {
            "wer": round(100 * self.wer, 2),
            "wer_ci95": [round(100 * lo, 2), round(100 * hi, 2)],
            "ser": round(100 * self.ser, 2),
            "sub": self.sub, "del": self.dele, "ins": self.ins,
            "words": self.words, "utts": self.utts,
            "confusion": self.confusion.tolist(),
        }
