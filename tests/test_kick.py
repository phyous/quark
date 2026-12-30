"""The kick sees what it kicks (quark/kick.py).

A sign was once taken the wrong way round: the head was to look down at the ball and looked at the ceiling, which also tipped the robot over backwards.
Nothing complained, and 52 million training steps were spent on it. These would have.

    uv run python tests/test_kick.py        (or with pytest)
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TABLE = ROOT / "assets" / "body_kick_v1.json"

from duck.kick import BALL_R, CAMERA_FOV, LOOK, in_picture  # noqa: E402

from quark.body import Body  # noqa: E402
from quark.house import Floor  # noqa: E402


def robot(ball=(0.0, 0.5), seed=0) -> Body:
    return Body(policy=ROOT / "assets" / "body_walk_v8.onnx", seed=seed, build="home_12v", gentle_head=True, reachable_head=True, smart_gaze=True, real_parts=True, soc=0.9,
                floor=Floor(ball=ball, rug=False, threshold=False), getup=ROOT / "assets" / "body_getup_v1.onnx", real_stops=True, roll_out=15.0, kick=TABLE)


def eye(b: Body):
    d = b._data
    return d.site_xpos[b._head], d.site_xmat[b._head].reshape(3, 3)


def far_out(b: Body) -> float:
    """How far below (-) or above the middle of the picture the ball's middle is, degrees."""
    p, R = eye(b)
    v = R.T @ (b.ball_state()[:3] - p)
    return math.degrees(math.atan2(v[2], v[0]))


def posed(look) -> Body:
    """The robot in its standing pose with its head as told, the ball in its place before the right foot."""
    b = robot()
    b.place(0.0, 0.0, 0.0)
    q, L = b.env.qpos[0], b.env.L
    q[np.asarray(L.actuator_qpos_adr)[5:9]] += look
    side = b.kick.swings[1]["place"]
    b.set_ball((q[0] + side[0], q[1] - side[1], BALL_R))
    b.state()
    return b


def test_head_looks_down_at_the_ball():
    b = posed(LOOK)
    assert eye(b)[1][2, 0] < -0.5, "the head is to look down (more than 30 degrees), and does not"
    assert in_picture(*eye(b), b.ball_state()[:3]), f"the ball in its place is {far_out(b):+.0f} degrees from the picture's middle, and the picture ends at {math.degrees(CAMERA_FOV[1]) / 2:.0f}"


def test_the_wrong_sign_is_noticed():
    b = posed(-LOOK)
    assert not in_picture(*eye(b), b.ball_state()[:3])


def test_ball_in_the_picture_from_the_last_look_to_the_strike():
    """Whole kicks, both feet: its middle in the picture when the swing begins, some of it still there at the strike (the trunk leans back)."""
    for seed, foot in ((1, -1), (2, 1), (3, -1), (4, 1)):
        b = robot(seed=seed)
        b.place(-0.8, 0.4, 0.0)
        for _ in range(50):
            b.step(np.zeros(7))
        while b.getup.phase:  # (some topple as they are set down)
            b.step(np.zeros(7))
        k, begun, struck, lowest = b.kick, None, None, 1.0
        k.ask(b, 0.3, 0.9, foot=foot)
        while k.phase and b.t < 40.0:
            before = k.phase
            s = b.step(np.zeros(7))
            lowest = min(lowest, s.up)
            if before != "swing" and k.phase == "swing" and begun is None:
                begun = in_picture(*eye(b), b.ball_state()[:3])
            if struck is None and math.hypot(*b.ball_state()[7:9]) > 0.05:
                p = eye(b)[0]
                size = math.degrees(math.asin(BALL_R / np.linalg.norm(b.ball_state()[:3] - p)))
                struck = abs(far_out(b)) < math.degrees(CAMERA_FOV[1]) / 2 + size
        assert k.log[-1]["how"] == "kicked", (seed, k.log)
        assert begun, f"robot {seed}: the ball was not in the picture when the swing began"
        assert struck, f"robot {seed}: nothing of the ball was in the picture at the strike"
        assert lowest > 0.8, f"robot {seed}: it leant over by {math.degrees(math.acos(lowest)):.0f} degrees"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
