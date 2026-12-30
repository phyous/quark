"""Generation 21's whole body in every day's use (quark/show/whole.py): asked for by its mind, and by itself when somebody pushes it.

    uv run pytest -q tests/test_whole.py
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QUARK_NEXT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quark import grow  # noqa: E402
from quark.house import Floor  # noqa: E402
from quark.show.pose import Poses  # noqa: E402
from quark.show.push import Over  # noqa: E402
from quark.show.whole import KID, Whole, side  # noqa: E402


class Scene:
    id, floor = "trial", Floor()


@pytest.fixture()
def body():
    import dataclasses

    b = grow.make_quark(dataclasses.replace(grow.GENERATIONS[-1], show=False, notebook=False), Scene, 41_000, soc=0.9).body
    b.place(0.0, 0.7, 0.0)
    return b


def go(body, whole, seconds, command=(0, 0, 0, 0.1, 0.1, 0, 0), until=None):
    seen = []
    for _ in range(int(seconds / 0.02)):
        body.step(whole.step(np.array(command, dtype=float), body.t, not body.state().down))
        seen.append((whole.poses.phase, body._yaw()))
        if until is not None and until():
            break
    return seen


def test_there_is_one_order_on_the_body(body):
    w = Whole(body)
    assert isinstance(body.rest, Over) and isinstance(body.rest.rest, Poses) and body.env.touch.rest is body.rest
    assert w.poses.guessed


def test_it_wags_when_asked_and_ends_by_itself(body):
    w = Whole(body)
    go(body, w, 2.0)
    w.play("wag", body.t)
    seen = go(body, w, 8.0, until=lambda: not w.busy)
    turned = np.degrees([y for p, y in seen if p == "play"])
    assert w.poses.why == "done" and body.falls == 0 and np.ptp(turned) > 10.0


def test_a_walk_ends_it(body):
    w = Whole(body)
    go(body, w, 2.0)
    w.play("dance", body.t)
    go(body, w, 3.0)
    assert w.busy
    go(body, w, 0.5, command=(0.2, 0, 0, 0.1, 0.1, 0, 0))
    assert not w.poses.phase and not w.part and body.falls == 0


def test_beside_a_small_child_its_rump_keeps_still(body):
    w = Whole(body)
    go(body, w, 2.0)
    w.near = KID - 0.1
    w.play("wag", body.t)
    turned = np.degrees([y for p, y in go(body, w, 8.0, until=lambda: not w.busy) if p == "play"])
    assert w.poses.why == "done" and np.ptp(turned) < 4.0
    w.near = None
    w.play("wag", body.t)
    go(body, w, 2.2)
    w.near = KID - 0.1  # it comes up while it wags
    go(body, w, 0.5)
    turned = np.degrees([y for p, y in go(body, w, 8.0, until=lambda: not w.busy) if p == "play"])
    assert w.poses.why == "done" and np.ptp(turned) < 4.0


def test_told_of_a_push_it_looks_at_whoever_it_was(body):
    from quark.show.push import Felt

    w = Whole(body)
    go(body, w, 2.0)
    body.shove(0.0, -0.35)  # from its left
    w.due = (body.t + 0.16, Felt(math.pi / 2, 0.35, 1.0))
    heads = []
    for _ in range(90):
        c = w.step(np.array([0, 0, 0, 0.1, 0.1, 0, 0.0]), body.t)
        body.step(c)
        heads.append(c[5])
    assert max(heads) > 0.8 and body.falls == 0
    assert [side(a) for a in (0.0, 1.5, 3.1, -1.5)] == ["in front", "your left", "behind", "your right"]
