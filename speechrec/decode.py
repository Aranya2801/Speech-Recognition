"""CTC decoding: greedy and prefix beam search."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from . import BLANK


def greedy(log_probs: np.ndarray) -> list[int]:
    """(T, C) log-probs -> label sequence (blanks and repeats removed)."""
    best = log_probs.argmax(axis=-1)
    out, prev = [], BLANK
    for b in best:
        b = int(b)
        if b != prev and b != BLANK:
            out.append(b)
        prev = b
    return out


def greedy_with_frames(log_probs: np.ndarray) -> list[tuple[int, int]]:
    """Like greedy, but also returns the frame where each label first fires."""
    best = log_probs.argmax(axis=-1)
    out, prev = [], BLANK
    for t, b in enumerate(best):
        b = int(b)
        if b != prev and b != BLANK:
            out.append((b, t))
        prev = b
    return out


def _logadd(*xs):
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


def prefix_beam(log_probs: np.ndarray, beam: int = 8, prune: float = -12.0) -> list[int]:
    """Standard CTC prefix beam search (no language model).

    Each prefix keeps two scores: ending in blank (pb) and ending in its last
    label (pnb). Symbols with log-prob below `prune` at a frame are skipped.
    """
    beams = {(): (0.0, -math.inf)}
    for lp in log_probs:
        nxt = defaultdict(lambda: (-math.inf, -math.inf))
        cand = [c for c in range(len(lp)) if lp[c] > prune] or [int(np.argmax(lp))]
        for prefix, (pb, pnb) in beams.items():
            total = _logadd(pb, pnb)
            for c in cand:
                p = float(lp[c])
                if c == BLANK:
                    b, nb = nxt[prefix]
                    nxt[prefix] = (_logadd(b, total + p), nb)
                    continue
                last = prefix[-1] if prefix else None
                ext = prefix + (c,)
                b, nb = nxt[ext]
                if c == last:
                    # a repeat only extends the prefix if a blank came between
                    nxt[ext] = (b, _logadd(nb, pb + p))
                    b2, nb2 = nxt[prefix]
                    nxt[prefix] = (b2, _logadd(nb2, pnb + p))
                else:
                    nxt[ext] = (b, _logadd(nb, total + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: _logadd(*kv[1]), reverse=True)[:beam])
    best = max(beams.items(), key=lambda kv: _logadd(*kv[1]))[0]
    return list(best)
