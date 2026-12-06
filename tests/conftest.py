"""Shared fixtures. A fake FSDD folder of tones stands in for the real data so tests run offline."""
import numpy as np
import pytest
import torch
from scipy.io import wavfile

SR = 8000


@pytest.fixture(scope="session")
def fake_fsdd(tmp_path_factory):
    root = tmp_path_factory.mktemp("fsdd")
    rec = root / "recordings"
    rec.mkdir()
    rng = np.random.default_rng(0)
    for speaker in ("george", "jackson", "theo"):
        for digit in range(10):
            for take in range(12):
                t = np.arange(int(0.3 * SR)) / SR
                x = 0.3 * np.sin(2 * np.pi * (300 + 150 * digit) * t)
                x = np.concatenate([np.zeros(400), x, np.zeros(400)]) + 0.001 * rng.standard_normal(len(x) + 800)
                wavfile.write(rec / f"{digit}_{speaker}_{take}.wav", SR, (x * 32767).astype(np.int16))
    return root


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    from speechrec.models import build

    cfg = {"name": "tiny", "split": "standard", "model": {"arch": "gru", "d_model": 32, "layers": 1, "dropout": 0.0}}
    torch.manual_seed(0)
    model = build(cfg["model"])
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    torch.save({"config": cfg, "state_dict": model.state_dict(), "epoch": 0, "val_wer": 100.0}, path)
    return path
