import io
import json

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

from speechrec.evaluate import conditions, corrupt
from speechrec.infer import Recognizer
from speechrec.serve import create_app


def wav_bytes(x, sr=16000):
    buf = io.BytesIO()
    wavfile.write(buf, sr, (x * 32767).astype(np.int16))
    return buf.getvalue()


def test_recognizer_runs_on_any_rate(tiny_checkpoint):
    rec = Recognizer(str(tiny_checkpoint))
    r = rec.transcribe(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1)
    assert r.duration == 2.0
    assert all(0 <= d <= 9 for d in r.digits)
    assert len(r.times) == len(r.digits)


def test_api_transcribe(tiny_checkpoint):
    client = TestClient(create_app(str(tiny_checkpoint)))
    assert client.get("/health").json()["ok"]
    assert "Spoken digit" in client.get("/").text
    audio = 0.2 * np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)
    r = client.post("/api/transcribe", content=wav_bytes(audio))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"text", "digits", "times", "duration"}
    json.dumps(body)


def test_api_rejects_garbage(tiny_checkpoint):
    client = TestClient(create_app(str(tiny_checkpoint)))
    assert client.post("/api/transcribe", content=b"").status_code == 400
    assert client.post("/api/transcribe", content=b"not a wav file at all").status_code == 400


def test_eval_conditions_are_deterministic(fake_fsdd):
    from speechrec.data import ClipBank, fixed_set, scan, split

    parts = split(scan(fake_fsdd))
    bank = ClipBank(parts["test"])
    babble = ClipBank(parts["val"] + parts["test"])
    items = fixed_set(bank, 3, seed=1)
    names = [n for n, _ in conditions()]
    assert names[0] == "clean" and "babble@0" in names and "reverb@0.6" in names
    for name, cond in conditions():
        a = corrupt(items, cond, babble)
        b = corrupt(items, cond, babble)
        assert all(np.array_equal(x, y) for (x, _), (y, _) in zip(a, b)), name
