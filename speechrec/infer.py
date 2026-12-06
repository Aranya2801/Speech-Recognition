"""Transcribe WAV files with a trained checkpoint.

    python -m speechrec.infer checkpoints/bigru_mct.pt my_recording.wav

Recordings longer than 8 seconds are split at pauses first, and each piece
is decoded on its own. Times are CTC spike positions. With the Conformer
they fall inside the spoken digit, with the streaming GRU near its end, and
with the BiGRU they come out about 0.2 s before the digit starts, so do not
use BiGRU times for alignment (see scripts/spike_timing.py).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import SAMPLE_RATE, labels_to_digits
from .data import load_wav
from .decode import greedy_with_frames, prefix_beam
from .evaluate import load_model
from .features import LogMel
from .vad import segments

FRAME_S = 0.04  # one output frame after 4x subsampling of 10 ms hops


@dataclass
class Result:
    text: str
    digits: list
    times: list
    duration: float


class Recognizer:
    def __init__(self, checkpoint: str, beam: int = 0):
        self.model, self.cfg = load_model(checkpoint)
        self.feat = LogMel(**self.cfg.get("features", {}))
        self.beam = beam

    @torch.no_grad()
    def _decode(self, audio: np.ndarray, offset_s: float = 0.0):
        f = torch.from_numpy(self.feat(audio)).unsqueeze(0)
        logp, olens = self.model(f, torch.tensor([f.shape[1]]))
        lp = logp[0, : olens[0]].numpy()
        spikes = greedy_with_frames(lp)
        if self.beam:
            labels = prefix_beam(lp, self.beam)
            if labels != [lab for lab, _ in spikes]:
                spikes = [(lab, None) for lab in labels]
        digits = labels_to_digits([lab for lab, _ in spikes])
        times = [None if t is None else round(offset_s + (t + 0.5) * FRAME_S, 2) for _, t in spikes]
        return digits, times

    def transcribe(self, audio: np.ndarray, split_long: bool = True) -> Result:
        audio = np.asarray(audio, np.float32)
        peak = np.abs(audio).max()
        if peak > 0:
            audio = audio * (0.5 / peak)  # microphone levels vary a lot
        dur = len(audio) / SAMPLE_RATE
        pieces = segments(audio) if (split_long and dur > 8.0) else [(0, len(audio))]
        digits, times = [], []
        for s, e in pieces or [(0, len(audio))]:
            d, t = self._decode(audio[s:e], s / SAMPLE_RATE)
            digits += d
            times += t
        return Result("".join(map(str, digits)), digits, times, round(dur, 2))

    def transcribe_file(self, path: str) -> Result:
        return self.transcribe(load_wav(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--beam", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rec = Recognizer(args.checkpoint, args.beam)
    for path in args.wavs:
        r = rec.transcribe_file(path)
        if args.json:
            print(json.dumps({"file": path, **asdict(r)}))
        else:
            print(f"{path}\t{r.text or '(nothing recognised)'}")


if __name__ == "__main__":
    main()
