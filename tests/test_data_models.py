import numpy as np
import pytest
import torch

from speechrec import NUM_CLASSES
from speechrec.data import ClipBank, fixed_set, scan, split, synthesize
from speechrec.dataset import SynthDigits, collate
from speechrec.features import LogMel
from speechrec.models import ConvSubsample, build


def test_scan_and_standard_split(fake_fsdd):
    clips = scan(fake_fsdd)
    assert len(clips) == 3 * 10 * 12
    parts = split(clips, "standard")
    assert {c.take for c in parts["test"]} == set(range(5))
    assert {c.take for c in parts["val"]} == set(range(5, 10))
    assert min(c.take for c in parts["train"]) == 10


def test_speaker_split_holds_speaker_out(fake_fsdd):
    parts = split(scan(fake_fsdd), "speaker:theo")
    assert {c.speaker for c in parts["test"]} == {"theo"}
    assert "theo" not in {c.speaker for c in parts["train"] + parts["val"]}
    with pytest.raises(ValueError):
        split(scan(fake_fsdd), "speaker:nobody")


def test_synthesize_is_single_speaker_and_seeded(fake_fsdd):
    bank = ClipBank(split(scan(fake_fsdd))["train"])
    a1, d1, s1 = synthesize(bank, np.random.default_rng(5))
    a2, d2, s2 = synthesize(bank, np.random.default_rng(5))
    assert d1 == d2 and s1 == s2 and np.array_equal(a1, a2)
    assert 1 <= len(d1) <= 7
    assert np.abs(a1).max() <= 0.99 + 1e-6


def test_fixed_set_reproducible(fake_fsdd):
    bank = ClipBank(split(scan(fake_fsdd))["test"])
    x = fixed_set(bank, 5, seed=3)
    y = fixed_set(bank, 5, seed=3)
    assert [d for _, d, _ in x] == [d for _, d, _ in y]


def test_dataset_and_collate(fake_fsdd):
    bank = ClipBank(split(scan(fake_fsdd))["train"])
    aug = {"speed": [0.9, 1.1], "specaug": True, "noise_prob": 1.0, "noises": ["white", "pink"]}
    ds = SynthDigits(bank, 6, seed=1, featurizer=LogMel(), aug=aug)
    x, lengths, targets, tlens = collate([ds[i] for i in range(6)])
    assert x.shape[0] == 6 and x.shape[2] == 40
    assert int(tlens.sum()) == len(targets)
    assert targets.min() >= 1 and targets.max() <= 10


@pytest.mark.parametrize("arch", ["bigru", "gru", "conformer"])
def test_model_shapes(arch):
    kw = {"arch": arch, "d_model": 48, "layers": 2}
    if arch == "conformer":
        kw["heads"] = 4
    model = build(kw)
    x = torch.randn(3, 120, 40)
    lengths = torch.tensor([120, 90, 50])
    logp, olens = model(x, lengths)
    assert logp.shape[0] == 3 and logp.shape[2] == NUM_CLASSES
    assert olens.tolist() == ConvSubsample.out_lengths(lengths).tolist()
    assert torch.allclose(logp.exp().sum(-1), torch.ones(logp.shape[:2]), atol=1e-4)


def test_conformer_ignores_padding():
    torch.manual_seed(0)
    model = build({"arch": "conformer", "d_model": 48, "layers": 2, "heads": 4}).eval()
    x = torch.randn(1, 100, 40)
    padded = torch.cat([x, torch.randn(1, 40, 40)], dim=1)
    a, la = model(x, torch.tensor([100]))
    b, lb = model(padded, torch.tensor([100]))
    n = int(la[0])
    assert torch.allclose(a[0, :n], b[0, :n], atol=1e-4)


def test_ctc_can_overfit_one_batch(fake_fsdd):
    torch.manual_seed(0)
    bank = ClipBank(split(scan(fake_fsdd))["train"])
    ds = SynthDigits(bank, 8, seed=2, featurizer=LogMel())
    batch = collate([ds[i] for i in range(8)])
    model = build({"arch": "bigru", "d_model": 64, "layers": 2, "dropout": 0.0})
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    losses = []
    for _ in range(60):
        x, lengths, targets, tlens = batch
        logp, olens = model(x, lengths)
        loss = ctc(logp.transpose(0, 1), targets, olens, tlens)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]
