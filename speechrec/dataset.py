"""Torch datasets that synthesise (and optionally corrupt) utterances on the fly."""
from __future__ import annotations

import numpy as np
import torch

from . import augment, digits_to_labels
from .data import ClipBank, synthesize
from .features import LogMel


class SynthDigits(torch.utils.data.Dataset):
    """A fresh set of `size` utterances per epoch, reproducible from (seed, epoch, index)."""

    def __init__(self, bank: ClipBank, size: int, seed: int, featurizer: LogMel, aug: dict | None = None):
        self.bank = bank
        self.size = size
        self.seed = seed
        self.feat = featurizer
        self.aug = aug or {}
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        audio, digits, speaker = synthesize(self.bank, rng)
        a = self.aug
        if a.get("speed"):
            audio = augment.speed(audio, float(rng.choice(a["speed"])))
        if a.get("reverb_prob", 0) > 0 and rng.random() < a["reverb_prob"]:
            lo, hi = a.get("rt60_range", (0.2, 1.0))
            audio = augment.reverberate(audio, float(rng.uniform(lo, hi)), rng)
        if a.get("noise_prob", 0) > 0 and rng.random() < a["noise_prob"]:
            kind = str(rng.choice(a.get("noises", augment.TRAIN_NOISES)))
            lo, hi = a.get("snr_range", (0, 25))
            # babble during training comes from the other training speakers only
            audio = augment.add_noise(audio, kind, float(rng.uniform(lo, hi)), rng,
                                      babble_bank=self.bank, speaker=speaker)
        feats = self.feat(audio)
        if a.get("specaug"):
            feats = augment.spec_augment(feats, rng)
        return torch.from_numpy(feats), torch.tensor(digits_to_labels(digits), dtype=torch.long)


class FixedSet(torch.utils.data.Dataset):
    """Pre-computed features for a list of (audio, digits) pairs."""

    def __init__(self, items, featurizer: LogMel):
        self.items = [(torch.from_numpy(featurizer(a)), torch.tensor(digits_to_labels(d), dtype=torch.long))
                      for a, d in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    feats, labels = zip(*batch)
    lengths = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    target_lengths = torch.tensor([len(lab) for lab in labels], dtype=torch.long)
    targets = torch.cat(labels)
    return x, lengths, targets, target_lengths
