import math

import numpy as np

from speechrec import digits_to_labels, labels_to_digits
from speechrec.decode import greedy, greedy_with_frames, prefix_beam
from speechrec.metrics import ErrorStats, align_counts


def onehot_logprobs(path, classes=11, sharp=8.0):
    lp = np.full((len(path), classes), -sharp)
    for t, c in enumerate(path):
        lp[t, c] = 0.0
    return lp - np.log(np.exp(lp).sum(1, keepdims=True))


def test_label_mapping_roundtrip():
    digits = [0, 9, 3, 3]
    assert labels_to_digits(digits_to_labels(digits)) == digits


def test_greedy_collapses_repeats_and_blanks():
    #       b  5  5  b  5  b  2  2
    path = [0, 6, 6, 0, 6, 0, 3, 3]
    assert greedy(onehot_logprobs(path)) == [6, 6, 3]


def test_greedy_frames():
    path = [0, 6, 6, 0, 3]
    assert greedy_with_frames(onehot_logprobs(path)) == [(6, 1), (3, 4)]


def test_beam_matches_greedy_on_peaky_output():
    rng = np.random.default_rng(0)
    for _ in range(20):
        path = list(rng.integers(0, 11, size=30))
        lp = onehot_logprobs(path)
        assert prefix_beam(lp, beam=4) == greedy(lp)


def test_beam_beats_greedy_when_paths_merge():
    # Frame-wise best path is blank-blank (empty output, p = 0.36), but the
    # label "1" collects 0.64 summed over its alignments.
    p = np.array([[0.6, 0.4], [0.6, 0.4]])
    lp = np.full((2, 11), -math.inf)
    lp[:, :2] = np.log(p)
    assert greedy(lp) == []
    assert prefix_beam(lp, beam=4, prune=-50) == [1]


def test_align_counts():
    assert align_counts([1, 2, 3], [1, 2, 3]) == (0, 0, 0)
    assert align_counts([1, 2, 3], [1, 3]) == (0, 1, 0)
    assert align_counts([1, 2, 3], [1, 2, 3, 4]) == (0, 0, 1)
    assert align_counts([1, 2, 3], [1, 5, 3]) == (1, 0, 0)
    assert align_counts([], [4, 4]) == (0, 0, 2)
    assert align_counts([7, 7], []) == (0, 2, 0)


def test_error_stats():
    s = ErrorStats()
    s.add([1, 2, 3, 4], [1, 2, 3, 4])
    s.add([5, 6], [5])
    assert math.isclose(s.wer, 1 / 6)
    assert math.isclose(s.ser, 0.5)
    d = s.as_dict()
    assert d["del"] == 1 and d["words"] == 6


def test_bootstrap_interval_contains_estimate():
    s = ErrorStats()
    for k in range(200):
        s.add([1, 2, 3, 4], [1, 2, 3, 4] if k % 10 else [1, 2, 3])
    lo, hi = s.wer_ci()
    assert lo <= s.wer <= hi
    assert hi - lo < 0.05


def test_align_ops_and_confusion():
    from speechrec.metrics import align

    assert align([1, 2, 3], [1, 4, 3]) == [("=", 1, 1), ("S", 2, 4), ("=", 3, 3)]
    assert [op for op, _, _ in align([1, 2, 3], [2, 3])] == ["D", "=", "="]
    s = ErrorStats()
    s.add([5, 9], [5, 1])
    assert s.confusion[5, 5] == 1 and s.confusion[9, 1] == 1
