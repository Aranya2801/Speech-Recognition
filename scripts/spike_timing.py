"""Where do CTC spikes land relative to the digit they label?

For each model, decode the clean test utterances greedily and compare the
time of each correctly placed spike with the true digit span (known exactly,
because the utterances are synthesised). Only utterances decoded without
errors are used, so spike k always belongs to digit k.

    python scripts/spike_timing.py runs/bigru_mct/best.pt runs/conformer_mct/best.pt ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from speechrec import labels_to_digits
from speechrec.data import ClipBank, scan, split, synthesize
from speechrec.decode import greedy_with_frames
from speechrec.evaluate import TEST_SEED, load_model
from speechrec.features import LogMel
from speechrec.infer import FRAME_S


@torch.no_grad()
def timing(ckpt, data, n=600):
    model, cfg = load_model(ckpt)
    feat = LogMel()
    bank = ClipBank(split(scan(data), cfg.get("split", "standard"))["test"])
    rng = np.random.default_rng(TEST_SEED)  # same utterances as evaluate.py
    inside, rel_end, rel_start, used = 0, [], [], 0
    for _ in range(n):
        spans = []
        audio, digits, _ = synthesize(bank, rng, spans=spans)
        f = torch.from_numpy(feat(audio)).unsqueeze(0)
        logp, olens = model(f, torch.tensor([f.shape[1]]))
        spikes = greedy_with_frames(logp[0, : olens[0]].numpy())
        if labels_to_digits([lab for lab, _ in spikes]) != digits:
            continue
        used += 1
        for (_, frame), (s, e) in zip(spikes, spans):
            # an output frame covers input frames 4t..4t+6, centred near 40t + 30 ms
            t = frame * FRAME_S + 0.03
            inside += s <= t <= e
            rel_end.append(t - e)
            rel_start.append(t - s)
    rel = np.array(rel_end) * 1000
    rs = np.array(rel_start) * 1000
    return {"name": cfg["name"], "utts": used, "spikes": len(rel),
            "inside_digit_pct": round(100 * inside / len(rel), 1),
            "ms_after_digit_start_median": round(float(np.median(rs)), 1),
            "ms_after_digit_end_median": round(float(np.median(rel)), 1),
            "ms_after_digit_end_p10": round(float(np.percentile(rel, 10)), 1),
            "ms_after_digit_end_p90": round(float(np.percentile(rel, 90)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--data", default="data/fsdd")
    ap.add_argument("--out", default="results/spike_timing.json")
    args = ap.parse_args()
    rows = [timing(c, args.data) for c in args.checkpoints]
    for r in rows:
        print(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
