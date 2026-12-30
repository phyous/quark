"""Generation 22 among furniture that does not give way: it notices that it stands against something, its map has things as long as they are, and its ways keep off them. None of it before 22.

    PATH=$PATH:/usr/sbin uv run pytest tests/test_against.py -q"""

import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["PATH"] += ":/usr/sbin"
os.environ["QUARK_NEXT"] = "1"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from quark import grow, reckon  # noqa: E402
from quark.mind import against as A  # noqa: E402
from quark.mind.decider import Track  # noqa: E402
from quark.mind.skills import AIR, Skills  # noqa: E402


def duck(tracks=()):
    """As much of a decider as it asks for."""
    d = types.SimpleNamespace(dt=0.02, pos=np.zeros(2), yaw=0.0, down=False, body=types.SimpleNamespace(), cfg=dict(skills=1.0), tracks={k.id: k for k in tracks}, _shapes=(0, None, None), where=None, against=None)
    d.skills, d.plan = Skills(), types.SimpleNamespace(route="somewhere")
    return d


def go(d, a, seconds, asked=(0.28, 0.0, 0.0), made=0.0, neck=0.0, turned=0.0, t0=0.0):
    """It asks for so much, and gets so far. -> what the legs were told in the end"""
    out = []
    for k in range(int(seconds / d.dt)):
        d.pos = d.pos + made * d.dt * np.array([np.cos(d.yaw), np.sin(d.yaw)])
        d.yaw += turned * d.dt
        load = np.zeros(14)
        load[A.LEANS] = neck * np.sin(0.5 * k)
        cmd = np.zeros(7)
        cmd[:3] = asked
        out.append(a.step(d, types.SimpleNamespace(t=t0 + k * d.dt, edge_behind=None), cmd, load)[:3])
    return np.array(out)


def test_walking_freely_it_notices_nothing():
    d, a = duck(), A.Against()
    out = go(d, a, 20.0, made=0.15, neck=0.004)
    assert not a.log and (out[:, 0] == 0.28).all()


def test_against_something_it_stands_and_remembers_the_place():
    d, a = duck(), A.Against()
    go(d, a, 3.0, made=0.15)
    at = d.pos.copy()
    out = go(d, a, 1.5, made=0.0, neck=0.06, t0=3.0)
    assert a.log and a.felt and d.plan.route is None
    assert np.hypot(*(np.array(a.felt[0]) - at - [A.AHEAD, 0.0])) < 0.02
    assert (out[:, 0] == 0.0).any()


def test_hung_by_a_foot_it_waits_longer_before_it_believes_it():
    d, a = duck(), A.Against()
    go(d, a, 2.0)
    assert not a.log
    go(d, a, 2.0, t0=2.0)
    assert a.log


def test_what_it_touches_beside_a_counter_is_the_rest_of_the_counter():
    k = Track("counter", "obstacle", "counter", np.array([0.0, 0.32]), 0.1, 0.0, 0.0, radius=0.15, box=(0.4, 0.15), solid=True)
    d, a = duck([k]), A.Against()
    d.pos, d.yaw = np.array([1.0, 0.0]), np.pi / 2
    go(d, a, 1.0, neck=0.06)
    assert not a.felt and k.pos[0] + k.box[0] > 1.2 and k.pos[0] - k.box[0] == pytest.approx(-0.4)
    a.forget(d)
    assert k.box == (0.4, 0.15) and k.pos[0] == 0.0


def test_its_beak_in_the_way_of_a_turn_it_goes_the_other_way_round():
    d, a = duck(), A.Against()
    out = go(d, a, 2.0, asked=(0.0, 0.0, 1.6), neck=0.06)
    assert out[-1, 2] == -A.GENTLY and not out[:, :2].any()
    out = go(d, a, 0.1, asked=(0.0, 0.0, -1.0), turned=-0.8, t0=2.0)  # (and now that is the shorter one)
    assert out[-1, 2] < 0.0 and not a.other
    d, a = duck(), A.Against()
    out = go(d, a, 4.0, asked=(0.0, 0.0, 1.6), neck=0.06)  # wedged: neither way
    assert out[:, 0].min() == -A.BACK_V and out[:, 0].max() == 0.0
    d, a = duck(), A.Against()
    out = go(d, a, 4.0, asked=(0.0, 0.0, 1.6), neck=0.06, turned=1.5)
    assert (out[:, 2] > 0.0).all() and not out[:, :2].any()


def test_only_from_generation_22():
    for g in grow.GENERATIONS:
        assert (g.decider.get("gives_way", 0.0) > 0.5) == (g.decider.get("whole_map", 0.0) > 0.5) == (g.gen >= 22), g.gen


def _ground(robot, gen):
    m = reckon.map_of(robot, gen)
    d = duck(m.tracks(Track).values())
    d.where, d.against = types.SimpleNamespace(out=(0.05, 0.02)), types.SimpleNamespace(felt=[], longer={})
    return m, d, d.skills.ground(d, 0.0)


@pytest.mark.parametrize("robot", range(reckon.MAPS))
def test_the_counter_has_no_gap_at_its_end(robot):
    """In the house there is none: it stands against the wall. On the maps of generation 20 it ended 40 to 130 cm before that, and its ways led through there."""
    m = reckon.map_of(robot, 22)
    c = m.things["counter"]
    wall = max((t for t in m.things.values() if t.kind == "wall" and t.box[1] > t.box[0]), key=lambda t: t.pos[0])
    assert wall.pos[0] - wall.box[0] - c.pos[0] - c.box[0] < 0.41  # (twice what its body needs)
    assert c.box[0] > reckon.map_of(robot, 20).things["counter"].box[0] + 0.1


def test_its_ways_keep_off_things_and_end_on_the_floor():
    for robot in range(reckon.MAPS):
        m, d, g = _ground(robot, 22)
        dock, kitchen, sofa = (m.things[k] for k in ("dock", "kitchen", "sofa"))
        for a, b in ((kitchen.pos, dock.pos), (sofa.pos + [0.0, sofa.box[1] + 0.3], kitchen.pos), (kitchen.pos, sofa.pos + [0.0, sofa.box[1] + 0.3])):
            w = g.way(a, b)
            assert w is not None, robot
            assert float(g.room(w[-1])[0]) >= 0.0 and float(np.hypot(*(w[-1] - b))) < 0.8, robot  # (robot 11 has its dock drawn beyond the wall: it goes as near as there is floor)
            mid = w[(np.hypot(*(w - w[0]).T) > 0.5) & (np.hypot(*(w - w[-1]).T) > 0.5)]
            assert float(g.room(mid).min()) > 0.05, robot
    assert AIR > 0.1
