"""Train a CTC model from a YAML config.

    python -m speechrec.train configs/bigru_mct.yaml --data data/fsdd
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import labels_to_digits
from .data import ClipBank, fixed_set, scan, split
from .dataset import FixedSet, SynthDigits, collate
from .decode import greedy
from .features import LogMel
from .metrics import ErrorStats
from .models import build, count_params


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


@torch.no_grad()
def score(model, loader) -> ErrorStats:
    model.eval()
    stats = ErrorStats()
    for x, lengths, targets, tlens in loader:
        logp, olens = model(x, lengths)
        logp = logp.numpy()
        refs = torch.split(targets, tlens.tolist())
        for k in range(len(refs)):
            hyp = greedy(logp[k, : olens[k]])
            stats.add(labels_to_digits(refs[k].tolist()), labels_to_digits(hyp))
    return stats


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def train(cfg: dict, data_root: str, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 1))
    torch.manual_seed(seed)
    np.random.seed(seed)

    clips = scan(data_root)
    parts = split(clips, cfg.get("split", "standard"))
    feat = LogMel(**cfg.get("features", {}))
    tcfg = cfg["train"]

    train_set = SynthDigits(ClipBank(parts["train"]), tcfg["utts_per_epoch"], seed, feat, cfg.get("augment"))
    val_items = [(a, d) for a, d, _ in fixed_set(ClipBank(parts["val"]), cfg.get("val_utts", 500), seed=777)]
    val_set = FixedSet(val_items, feat)

    loader = torch.utils.data.DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True,
                                         collate_fn=collate, num_workers=tcfg.get("workers", 0),
                                         persistent_workers=tcfg.get("workers", 0) > 0)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=64, collate_fn=collate)

    model = build(cfg["model"])
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.01))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    total = tcfg["epochs"] * len(loader)
    warmup = tcfg.get("warmup_steps", 300)

    print(f"[{cfg['name']}] {n_params / 1e6:.2f}M params, {total} steps, split={cfg.get('split', 'standard')}")
    history, best, step = [], float("inf"), 0
    t0 = time.time()
    for epoch in range(tcfg["epochs"]):
        model.train()
        train_set.set_epoch(epoch)
        running, n = 0.0, 0
        for x, lengths, targets, tlens in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, tcfg["lr"])
            logp, olens = model(x, lengths)
            loss = ctc(logp.transpose(0, 1), targets, olens, tlens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("clip", 5.0))
            opt.step()
            running += loss.item()
            n += 1
            step += 1
        val = score(model, val_loader)
        row = {"epoch": epoch + 1, "loss": round(running / n, 4), "val_wer": round(100 * val.wer, 2),
               "val_ser": round(100 * val.ser, 2), "minutes": round((time.time() - t0) / 60, 1)}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val.wer <= best:
            best = val.wer
            torch.save({"config": cfg, "state_dict": model.state_dict(), "epoch": epoch + 1,
                        "val_wer": 100 * val.wer}, out / "best.pt")

    with open(out / "history.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    summary = {"name": cfg["name"], "params": n_params, "best_val_wer": round(100 * best, 2),
               "train_minutes": round((time.time() - t0) / 60, 1)}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data", default="data/fsdd")
    ap.add_argument("--out", default=None, help="run directory (default runs/<name>)")
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. train.epochs=5")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set)
    train(cfg, args.data, args.out or f"runs/{cfg['name']}")


if __name__ == "__main__":
    main()
