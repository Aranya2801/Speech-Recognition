"""Acoustic models. All of them map (B, T, n_mels) log-mels to (B, T/4, classes) CTC log-probs."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import NUM_CLASSES


class ConvSubsample(nn.Module):
    """Two stride-2 3x3 convs: 4x fewer frames (10 ms -> 40 ms), 20 ms of lookahead."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.ReLU(),
        )
        f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * f, d_model)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        lengths = torch.div(lengths - 3, 2, rounding_mode="floor") + 1
        return torch.div(lengths - 3, 2, rounding_mode="floor") + 1

    def forward(self, x, lengths):
        x = self.conv(x.unsqueeze(1))  # B, C, T', F'
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        return x, self.out_lengths(lengths).clamp(min=1, max=t)


class RNNCTC(nn.Module):
    def __init__(self, n_mels=40, d_model=192, layers=3, bidirectional=True, dropout=0.15):
        super().__init__()
        self.bidirectional = bidirectional
        self.sub = ConvSubsample(n_mels, d_model)
        self.rnn = nn.GRU(d_model, d_model, num_layers=layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model * (2 if bidirectional else 1), NUM_CLASSES)

    def forward(self, x, lengths):
        x, lengths = self.sub(x, lengths)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return F.log_softmax(self.head(self.drop(out)), dim=-1), lengths


class FeedForward(nn.Module):
    def __init__(self, d, mult=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(d * mult, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    # LayerNorm instead of the paper's BatchNorm: padded frames would leak into BN statistics
    def __init__(self, d, kernel=15, dropout=0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.ln2 = nn.LayerNorm(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        y = F.glu(self.pw1(self.ln(x).transpose(1, 2)), dim=1)
        # zero the padding right before the depthwise conv, otherwise it bleeds into the last real frames
        y = y.masked_fill(pad_mask.unsqueeze(1), 0.0)
        y = self.dw(y).transpose(1, 2)
        y = F.silu(self.ln2(y)).transpose(1, 2)
        return self.drop(self.pw2(y).transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, d, heads=4, kernel=15, dropout=0.1):
        super().__init__()
        self.ff1 = FeedForward(d, dropout=dropout)
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, kernel, dropout)
        self.ff2 = FeedForward(d, dropout=dropout)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x, pad_mask):
        x = x + 0.5 * self.ff1(x)
        y = self.ln_att(x)
        y, _ = self.att(y, y, y, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(y)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.ln_out(x)


def sinusoids(t: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(t, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(t, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class ConformerCTC(nn.Module):
    def __init__(self, n_mels=40, d_model=144, layers=4, heads=4, kernel=15, dropout=0.1):
        super().__init__()
        self.sub = ConvSubsample(n_mels, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, heads, kernel, dropout) for _ in range(layers)])
        self.head = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, x, lengths):
        x, lengths = self.sub(x, lengths)
        t = x.size(1)
        pad_mask = torch.arange(t, device=x.device)[None, :] >= lengths[:, None]
        x = self.drop(x + sinusoids(t, x.size(2), x.device))
        for blk in self.blocks:
            x = blk(x, pad_mask)
        return F.log_softmax(self.head(x), dim=-1), lengths


def build(cfg: dict) -> nn.Module:
    cfg = dict(cfg)
    arch = cfg.pop("arch")
    if arch == "bigru":
        return RNNCTC(bidirectional=True, **cfg)
    if arch == "gru":
        return RNNCTC(bidirectional=False, **cfg)
    if arch == "conformer":
        return ConformerCTC(**cfg)
    raise ValueError(f"unknown arch {arch!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
