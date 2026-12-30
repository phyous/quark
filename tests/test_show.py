"""The show (quark/show): one order on the body, and what the robot's own program lets a piece do. On one emulated robot; the counting is done by quark/show/act_trials.py."""

import math
import os

import numpy as np
import pytest

os.environ["PATH"] += ":/usr/sbin"

from quark.show import act as A
from quark.show import tune as T


def test_the_dance_asks_nothing_of_the_servos_that_they_cannot_do():
    for bpm in (64.0, 107.0, 130.0):
        k = A.asks(bpm, 1.05 * A.Groove.ROUND * 60.0 / bpm)  # (the whole round)
        assert k["legs"] < 4.6 and k["sudden"] < 95.0 and k["head"] <= 2.31 and k["knees"][1] < 100.0


def test_the_dance_is_low_on_every_beat_that_is_to_be_seen_and_no_two_bars_are_alike():
    g = A.Groove
    seen = [k for k in range(4, 4 + int(g.ROUND)) if g.seen(k) >= 7.0]
    assert len(seen) >= 0.85 * g.ROUND
    bars = g.Y[:, :9].reshape(int(g.ROUND) // 4, -1, 9)  # all of it but the weight ahead
    size = g.Y[:, :9].std(axis=0)
    for i in range(len(bars)):
        for j in range(i):
            assert np.sqrt((((bars[i] - bars[j]) / size) ** 2).mean()) > 0.6


def test_a_shorter_tune_has_its_beats_where_it_says():
    x, at = T.tune(107.0, A.BARS)
    assert len(at) == A.BEATS == 4 * len(A.BARS)
    bpm, taps = T.heard(x)
    assert abs(bpm - 107.0) < 0.6
    assert np.median([np.abs(taps - t).min() for t in at]) < 0.02
    assert len(T.tune(107.0)[1]) == T.BEATS


class Ears:
    has, sure = True, 0.9

    def __init__(self, tempo, first):
        self.tempo, self.first, self.now = tempo, first, 0.0

    def beats(self, n):
        per = 60.0 / self.tempo
        k = math.floor((self.now - self.first) / per) + 1
        return [self.first + (k + j) * per for j in range(n)]


@pytest.mark.parametrize("tempo,bobs", [(66.0, 66.0), (120.0, 120.0), (150.0, 75.0), (166.0, 83.0)])
def test_the_beat_is_set_anew_in_a_pause_and_goes_on(tempo, bobs):
    e = Ears(tempo, 0.31)
    h = A.Heard(e, began=10.0)
    e.now = 8.0
    assert h.take() and h.bpm == pytest.approx(bobs)
    on = lambda t: min(abs((t - 10.0 - 0.31) * tempo / 60.0 - k) for k in range(100)) < 1e-6
    b = math.ceil(h.beat(18.0))
    assert on(h.first + b * 60.0 / h.bpm)
    # ten seconds later the ears know it a little better: the beat it counts goes on, and lies on theirs
    e.now, e.tempo, was = 18.0, tempo * 1.002, h.beat(28.0)
    assert h.take()
    assert abs(h.beat(28.0) - was) < 0.5
    b = math.ceil(h.beat(28.0))
    t = h.first + b * 60.0 / h.bpm - 10.0
    assert min(abs(t - x) for x in e.beats(4)) < 1e-6
