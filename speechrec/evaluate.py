"""Score a checkpoint on the test speakers under clean, noisy and reverberant conditions.

    python -m speechrec.evaluate runs/bigru_mct/best.pt --data data/fsdd

The clean test utterances are generated once from a fixed seed, and every
corrupted condition reuses them with its own fixed noise seed, so different
models are scored on identical audio.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from . import SAMPLE_RATE, augment, labels_to_digits
from .data import ClipBank, fixed_set, scan, split
from .decode import greedy, prefix_beam
from .features import LogMel
from .metrics import ErrorStats
from .models import build, count_params

SNRS = (20, 10, 5, 0)
RT60S = (0.3, 0.6, 0.9)
TEST_SEED = 1234


def load_model(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build(cfg["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def conditions():
    yield "clean", None
    for kind in augment.TEST_NOISES:
        for snr in SNRS:
            yield f"{kind}@{snr}", (kind, snr)
    for rt in RT60S:
        yield f"reverb@{rt}", ("reverb", rt)


def corrupt(items, cond, babble_bank):
    if cond is None:
        return [(a, d) for a, d, _ in items]
    kind, level = cond
    rng = np.random.default_rng(zlib.crc32(f"{kind}{level}".encode()))
    out = []
    for audio, digits, spk in items:
        if kind == "reverb":
            y = augment.reverberate(audio, level, rng)
        else:
            y = augment.add_noise(audio, kind, level, rng, babble_bank=babble_bank, speaker=spk)
        out.append((y, digits))
    return out


@torch.no_grad()
def run(model, feat, pairs, batch=64, beam: int = 0, keep_examples=False) -> ErrorStats:
    stats = ErrorStats()
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        feats = [torch.from_numpy(feat(a)) for a, _ in chunk]
        lengths = torch.tensor([f.shape[0] for f in feats])
        x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
        logp, olens = model(x, lengths)
        logp = logp.numpy()
        for k, (_, ref) in enumerate(chunk):
            lp = logp[k, : olens[k]]
            hyp = prefix_beam(lp, beam) if beam else greedy(lp)
            stats.add(ref, labels_to_digits(hyp), keep_example=keep_examples)
    return stats


@torch.no_grad()
def real_time_factor(model, feat, pairs, n=100) -> float:
    """Single-thread, batch-1 processing time divided by audio duration."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    audio_s, t0 = 0.0, time.perf_counter()
    for a, _ in pairs[:n]:
        f = torch.from_numpy(feat(a)).unsqueeze(0)
        model(f, torch.tensor([f.shape[1]]))
        audio_s += len(a) / SAMPLE_RATE
    elapsed = time.perf_counter() - t0
    torch.set_num_threads(threads)
    return elapsed / audio_s


def evaluate(ckpt_path, data_root, n_utts=600, beam=8) -> dict:
    model, cfg = load_model(ckpt_path)
    feat = LogMel(**cfg.get("features", {}))
    clips = scan(data_root)
    scheme = cfg.get("split", "standard")
    parts = split(clips, scheme)
    test_bank = ClipBank(parts["test"])
    # babble is made from clips the model never trained on, minus the target speaker
    babble_bank = ClipBank(parts["val"] + (parts["test"] if scheme == "standard" else []))
    items = fixed_set(test_bank, n_utts, TEST_SEED)

    result = {"name": cfg["name"], "split": scheme, "arch": cfg["model"]["arch"],
              "params": count_params(model), "test_utts": n_utts, "conditions": {}}
    for name, cond in conditions():
        pairs = corrupt(items, cond, babble_bank)
        stats = run(model, feat, pairs, keep_examples=(name in ("clean", "babble@5")))
        result["conditions"][name] = stats.as_dict()
        if stats.examples:
            result.setdefault("examples", {})[name] = stats.examples[:8]
        print(f"{cfg['name']:>16} {name:>12}  WER {100 * stats.wer:6.2f}  SER {100 * stats.ser:6.2f}", flush=True)

    clean = corrupt(items, None, babble_bank)
    if beam:
        noisy = corrupt(items, ("babble", 5), babble_bank)
        result["beam"] = {
            "beam_size": beam,
            "clean": run(model, feat, clean, beam=beam).as_dict(),
            "babble@5": run(model, feat, noisy, beam=beam).as_dict(),
        }
    result["rtf_1thread"] = round(real_time_factor(model, feat, clean), 4)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--data", default="data/fsdd")
    ap.add_argument("--utts", type=int, default=600)
    ap.add_argument("--beam", type=int, default=8, help="0 skips the beam search comparison")
    ap.add_argument("--out", default=None, help="json path (default: next to the checkpoint)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    res = evaluate(args.checkpoint, args.data, args.utts, args.beam)
    out = Path(args.out) if args.out else Path(args.checkpoint).with_name("eval.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
