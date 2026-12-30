"""The house as physics. Solid furniture belongs to generation 21: the floors of the generations before it must stay what they were.

    PATH=$PATH:/usr/sbin uv run pytest tests/test_house.py -q"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["PATH"] += ":/usr/sbin"
os.environ["QUARK_NEXT"] = "1"
os.environ.pop("QUARK_SOLID", None)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from quark.house import GOAL_SPOT, Floor, furniture  # noqa: E402


def _model(f):
    from duck import getup

    getup.register()
    return f.model("touch_backlash", 0.002, 0)


def _solid_for_the_robot(m) -> list[str]:
    return [m.geom(i).name for i in range(m.ngeom) if m.geom(i).name.startswith("house_") and int(m.geom_contype[i]) & 1]


def test_up_to_generation_20_nothing_but_the_floor_stops_the_robot():
    for f in (Floor(), Floor(ball=(0.2, 0.3), goal=GOAL_SPOT)):
        assert set(_solid_for_the_robot(_model(f))) == {"house_rug", "house_threshold"}


def test_solid_everything_that_is_walked_round_is_there():
    m = _model(Floor(solid=True, ball=(0.2, 0.3), goal=GOAL_SPOT))
    names = " ".join(_solid_for_the_robot(m))
    for o in furniture():
        if o.solid:
            assert ("coffee_top" if o.kind == "coffee_table" else o.kind) in names, o.kind
    assert "house_goal0" in names
    # and the ball meets each thing once
    ball = [m.geom(i).name for i in range(m.ngeom) if int(m.geom_contype[i]) & 2]
    assert len(ball) == len(set(ball)) and set(ball) >= {n for n in names.split() if n not in ("house_rug", "house_threshold")}


@pytest.mark.parametrize("solid", [False, True])
def test_walking_into_the_sofa(solid):
    """Straight at it, told to go on for eight seconds."""
    from quark import trials as T

    b = T._body(str(ROOT / "assets/body_walk_v9.onnx"), "slim_g32", 7, Floor(solid=solid, rug=False), getup=str(ROOT / "assets/body_getup_v1.onnx"))
    b.place(-1.3, -1.6, -np.pi / 2)
    y = 0.0
    for _ in range(400):
        y = min(y, float(b.step(np.array([0.25, 0, 0, 0.1, 0.1, 0, 0])).pos[1]))
    assert (y > -2.15) == solid, y  # (the sofa's front edge)


def test_a_generation_says_whether_its_house_is_solid():
    import dataclasses

    from quark import grow

    class Scene:
        id, floor = "test", Floor()

    g = grow.BY_GEN[20]
    assert not g.solid_house
    q = grow.make_quark(dataclasses.replace(g, solid_house=True, notebook=False), Scene, 0, soc=0.9)
    assert "house_sofa" in " ".join(_solid_for_the_robot(q.body.env.models[0]))




def test_a_kick_beside_the_stairs():
    """From generation 21 the cliff sensor has the last word while the kick has the legs: a ball a hand's breadth from the stairs is left there. (Without it, off by default, 15 of 48 went over.)"""
    import dataclasses

    from quark import grow

    class S:
        id, floor = "edge", Floor(ball=(-0.3, 1.95), rug=False, threshold=False)

    b = grow.make_quark(dataclasses.replace(grow.BY_GEN[20], kick_edge=True), S, 55_501, soc=0.9).body
    b.place(-0.4, 1.2, 1.5)
    for _ in range(50):
        b.step(np.zeros(7))
    b.kick.ask(b, -1.5, 0.9)
    most = -9.0
    while b.kick.phase and b.t < 40:
        b.step(np.zeros(7))
        most = max(most, float(b.env.qpos[0, 1]) - 2.1)
    assert most < -0.1 and b.kick.log[-1]["how"] == "too near an edge" and b.falls == 0, (most, b.kick.log)
    assert grow.make_quark(grow.BY_GEN[20], S, 55_501, soc=0.9).body.edge_sense is None


def test_its_own_head_stirs_it():
    """touch="load+head", from generation 21: standing at ease it looks about, and its knees stay as they are."""
    from quark.body import ASSETS, Body

    rests = {}
    for touch in ("load", "load+head"):
        b = Body(policy=ASSETS / "body_walk_v9.onnx", seed=55_600, build="slim_g32", floor=Floor(rug=False, threshold=False), gentle_head=True, reachable_head=True, smart_gaze=True, real_parts=True, real_stops=True, touch=touch, fresh_start=True)
        b.place(0.0, 0.5, 0.0)
        rng, on, was = np.random.default_rng(4), 0, False
        c = np.array([0, 0, 0, 0.1, 0.1, 0, 0], dtype=float)
        for i in range(40 * 50):
            if i > 400 and i % 150 == 0:
                c[3:6] = rng.uniform((-0.2, -0.3, -0.9), (0.5, 0.3, 0.9))
            b.step(c)
            on, was = on + (was and not b.rest.on), b.rest.on
        rests[touch] = on
    assert rests["load+head"] <= 1 < rests["load"], rests
