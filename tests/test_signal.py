import numpy as np
import pytest

from speechrec import augment
from speechrec.features import LogMel, mel_filterbank
from speechrec.vad import active_power, segments, trim

SR = 8000


def tone(seconds, freq=440.0, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_trim_removes_silence():
    x = np.concatenate([np.zeros(4000), tone(0.5), np.zeros(4000)]).astype(np.float32)
    y = trim(x, pad_ms=0)
    assert 0.45 * SR < len(y) < 0.6 * SR


def test_segments_finds_two_bursts():
    gap = np.zeros(SR)
    x = np.concatenate([gap, tone(0.4), gap, tone(0.4), gap]).astype(np.float32)
    segs = segments(x)
    assert len(segs) == 2
    assert segs[0][1] < segs[1][0]


@pytest.mark.parametrize("snr", [20, 5, 0])
def test_mix_hits_target_snr(snr):
    rng = np.random.default_rng(0)
    speech = np.concatenate([np.zeros(2000), tone(1.0, amp=0.2), np.zeros(2000)]).astype(np.float32)
    noise = augment.white(len(speech), rng)
    y = augment.mix(speech, noise, snr)
    added = y - speech
    measured = 10 * np.log10(active_power(speech) / np.mean(added**2))
    assert abs(measured - snr) < 0.5


def test_pink_noise_has_falling_spectrum():
    x = augment.pink(2**15, np.random.default_rng(1))
    p = np.abs(np.fft.rfft(x)) ** 2
    low, high = p[10:200].mean(), p[8000:12000].mean()
    assert low > 20 * high


def test_reverb_keeps_length_and_level():
    rng = np.random.default_rng(2)
    x = tone(1.0)
    y = augment.reverberate(x, 0.6, rng)
    assert len(y) == len(x)
    assert np.isclose(np.mean(y**2), np.mean(x**2), rtol=0.05)


def test_speed_perturb_changes_length():
    x = tone(1.0)
    assert len(augment.speed(x, 1.1)) == pytest.approx(len(x) / 1.1, abs=2)
    assert len(augment.speed(x, 0.9)) == pytest.approx(len(x) / 0.9, abs=2)


def test_specaugment_masks_something():
    rng = np.random.default_rng(3)
    f = np.ones((200, 40), np.float32)
    g = augment.spec_augment(f, rng, freq_masks=2, freq_width=8, time_masks=2)
    assert g.shape == f.shape
    assert (g == 0).any()
    assert f.min() == 1.0  # input untouched


def test_logmel_shape_and_normalisation():
    feat = LogMel()
    x = tone(1.0) + 0.01 * np.random.default_rng(4).standard_normal(SR).astype(np.float32)
    f = feat(x)
    assert f.shape == (feat.num_frames(SR), 40)
    assert np.allclose(f.mean(axis=0), 0, atol=1e-4)


def test_logmel_tone_lands_in_right_band():
    fb = mel_filterbank(40, 256, SR, 20, 3900)
    centres = (fb * np.linspace(0, SR / 2, 129)).sum(1) / fb.sum(1)
    feat = LogMel()
    raw = feat.fb  # same filters
    assert raw.shape == fb.shape
    x = tone(0.5, freq=1000.0)
    spec = np.abs(np.fft.rfft(x[:256] * np.hamming(256))) ** 2
    band = int(np.argmax(spec @ fb.T))
    assert abs(centres[band] - 1000) < 150
