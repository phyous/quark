"""The trials: how good are these legs, in real units, with no ceiling?

    uv run python -m quark.trials [--policy assets/body_walk_v6.onnx] [--build home_12v] [--out runs/trials/v6.json] [--against runs/trials/gen15.json]

The robotics benchmark (quark/bench.py) gives marks out of 100, and most of them are full: a robot twice as good would
score the same. These are plain measurements, each of which can go on improving:

metres_per_fall   metres walked per fall about a room strewn with toys, a rug in it, while being bumped into (a shove of
                  0.3 to 0.6 m/s every 15 to 25 s, about what a passing child gives). Higher is better
come_s            seconds to reach someone who calls from 3 m away, starting from facing any way. Lower
turn_s            seconds to turn right round (180 degrees) on the spot to face a voice behind it. Lower
strip_s           seconds to get over a door strip 11 mm high and 75 mm wide, walking square at it; a try that has not
                  made it in 60 s counts 60, and each fall costs the 8 s it takes someone to stand it up. Lower
shove_ms          the shove (m/s of sudden speed) that knocks it over half the time, standing and walking, any direction. Higher
heat_w            heat made in the hottest leg servo over a home's worth of doing (a quarter walking, the rest standing,
                  the head looking about), watts. Lower: it is what limits how long it can be up
wh_100m           battery used by the servos for 100 m of walking, watt hours. Lower
footfall_cms      how fast the soles meet the floor, cm/s: what makes it loud. Lower
missed_pct        from a standstill, fifteen things a home asks for, one at a time: turns of 0.3 to 1.8 rad/s each way, walks of 0.05 to
                  0.3 m/s, a step back. How far what it does over the next seconds is from what was asked, on average
                  (100: it does nothing, or something else altogether). Lower. Added 2026-12-21, when the best legs by the
                  other nine turned out not to answer a gentle call to the left at all: those ask for full speed only
head_shake_dps    how much the head shakes while walking with its eyes on one spot, degrees a second: what blurs the
                  camera and makes it look like a machine. Lower

``x`` is each measure's improvement over a reference run (generation 15: runs/trials/gen15.json), as a multiple, never
counted as more than 4 or less than a quarter so that no single trick can carry the total; ``legs_x`` is their
geometric mean. 2.0 is "twice as good".

With ``--getup`` (a getting-up policy, metal-mjx duck/getup.py) three more, kept apart so that ``legs_x`` stays what it was:

getup_percent     of 200 ways of lying on the floor (half of them dropped any way up with any joint angles, half shoved over
                  while walking; half on a hard floor, half on a rug), how many end with it on its feet by itself within
                  8 s and still there 2 s after the walking policy has taken over. Higher
getup_s           seconds that takes, from the moment it starts (half a second after it has come to rest): the median. Lower
metres_per_help   metres walked in the room of ``metres_per_fall`` for each time a person has to stand it up. Without a
                  getting-up policy every fall is one. Higher

With ``--asks GEN`` (generation 18 on: the first that carries out plans, quark/mind/plan.py) two more, on their own as well. No language
model: the plan is given, in the words the brain would write, to that generation's decider in its own body with its own eyes,
every robot's camera out by a few per cent, and what counts is measured in the physics:

asks_circle_percent   "ring coffee_table 1 left" and its like: how many of the robots walked right round (345 degrees a lap about its true
                  middle, the way they were told) without falling. Half the ways round are narrow: toys left lying on all four
                  sides of the table, somebody standing against it, the little goal by the kitchen counter, the rug by the sofa. Higher
asks_goal_percent "push goal", ball and robot anywhere in the living room: how many have the whole ball over the line and at rest within
                  75 s (as many touches as they like) without falling on the way. A goal after a fall does not count here; how many
                  there were is in ``detail``, with every fall. Higher

The best of twenty experiments looks better than it is on the robots and floors that picked it. So what is published is
measured with ``--final``: other seeds (other wear in the servos, other toys, other shoves), which no experiment is ever
scored on, against generation 15 on the same ones.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEASURES = {  # direction (+1 higher is better), unit, plain words for the site
    "metres_per_fall": (+1, "m", "walks between falls, in a room full of toys, being bumped into"),
    "come_s": (-1, "s", "to reach you when you call from 3 m away"),
    "turn_s": (-1, "s", "to turn right round to face a voice behind it"),
    "strip_s": (-1, "s", "to get over a door strip"),
    "missed_pct": (-1, "%", "off from what it was asked to do, slow or quick, left or right"),
    "shove_ms": (+1, "m/s", "the shove it can take before it falls"),
    "heat_w": (-1, "W", "of heat in its hardest-working leg motor"),
    "wh_100m": (-1, "Wh", "of battery to walk 100 m"),
    "footfall_cms": (-1, "cm/s", "how hard its feet land"),
    "head_shake_dps": (-1, "deg/s", "how much its head shakes as it walks"),
}
GETUP_MEASURES = {
    "getup_percent": (+1, "%", "of its falls it gets up from by itself"),
    "getup_s": (-1, "s", "to get up"),
    "metres_per_help": (+1, "m", "walks for each time someone has to stand it up"),
}
ASK_MEASURES = {
    "asks_circle_percent": (+1, "%", "walk right round what they are asked to, the way they are told"),
    "asks_goal_percent": (+1, "%", "put the ball in the goal within 75 s, wherever it lies"),
}
KICK_MEASURES = {
    "kick_aim_deg": (-1, "deg", "off from where it was asked to send the ball (rms, of the balls it struck)"),
    "kick_speed_pct": (-1, "%", "off from the speed it was asked for"),
    "kick_struck_pct": (+1, "%", "of the kicks it was asked for were struck, with the foot and in the swing"),
    "kick_falls_pct": (-1, "%", "of its kicks end in a fall"),
    "kick_s": (-1, "s", "from being asked, half a metre to two metres from the ball, to the strike"),
    "kick_goal_1m_pct": (+1, "%", "of its kicks from 1 m go into the little goal (60 cm wide), one try each"),
    "kick_goal_2m_pct": (+1, "%", "of its kicks from 2 m do"),
}
GAZE = [0.1, 0.1, 0.0, 0.0]
FINAL = 500  # the first of the seeds kept back for generations up to 18. They have been looked at since, while 19 was being made
SEALED = 60_000  # the final seeds from generation 19 on (--sealed). NOBODY LOOKS AT THEM BEFORE A GENERATION IS FROZEN: they are for its published figures, once, and for
# older generations set beside it on the same seeds. Trying things out: 0 to 499, 1000 to 19999, 30000 to 59999 (the kick's swings were found with the robots 20000 to 23500)


def _body(policy, build, seed, floor=None, soc=0.9, getup=None, kick=None):  # (QUARK_STRAIGHT_BALL=1: --straight-ball)
    from .body import Body

    kw = dict(floor=floor) if floor is not None else dict(ground="lab")
    if kick:
        kw["kick"] = kick
    if os.environ.get("QUARK_STRAIGHT_BALL") == "1":
        kw["straight_ball"] = True
    if os.environ.get("QUARK_FRESH_START") == "1":  # --fresh-start: set down as from generation 20 on
        kw["fresh_start"] = True
    if os.environ.get("QUARK_ONE_SWITCH") == "1":  # getting up hands over without both foot switches as well, as from generation 20 on
        kw["one_switch"] = True
    if os.environ.get("QUARK_TOUCH"):  # "load": no foot switches (quark/body.py)
        kw["touch"] = os.environ["QUARK_TOUCH"]
    if os.environ.get("QUARK_DELAY_MS"):  # a steady delay, as from generation 20 on (quark/body.py)
        kw["delay_ms"] = float(os.environ["QUARK_DELAY_MS"])
    getup = getup or os.environ.get("QUARK_GETUP") or None  # --whole: every trial on the robot whose parts touch and that gets up by itself
    b = Body(policy=policy, seed=seed, build=build, gentle_head=True, reachable_head=True, smart_gaze=True, real_parts=True, soc=soc, getup=getup, real_stops=True, roll_out=float(os.environ["QUARK_ROLL_OUT"]) if os.environ.get("QUARK_ROLL_OUT") else None, **kw)
    if os.environ.get("QUARK_TRIAL_STEER") == "1":  # --steer: it turns towards a place by the law of generation 19
        from .steer import Keeper, Steer

        b.steer, b.steer_asked = Steer(least=b.turn_least), 0.0
        if b.pace is not None:
            k = Keeper(b.pace.lo, b.pace.hi, b.pace.dt)
            k.steer, b.pace = b.steer, k
    if os.environ.get("QUARK_BUILT"):  # --as-built: with what its builder got wrong (quark/built.py)
        from .built import as_built

        as_built(b, os.environ["QUARK_BUILT"], seed)
    return b


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _towards(b, s, target):
    """Walk to a point: turn on the spot until roughly facing it, then walk, steering."""
    d = np.asarray(target) - s.pos[:2]
    err = _wrap(math.atan2(d[1], d[0]) - s.yaw)
    wmax, vmax = min(b.limits["wz"][1], 2.0), b.limits["vx"][1]
    law = getattr(b, "steer", None)
    if law is not None:  # (``errand`` and ``come`` ask here once a step, and do what they are told)
        law.feel(s.yaw, b.dt, b.steer_asked)
        turn = b.steer_asked = law.ask(math.atan2(d[1], d[0]), wmax if abs(err) > 0.7 else 0.6 * wmax, walking=abs(err) <= 0.7)
        return np.array([0.0 if abs(err) > 0.7 else vmax * max(0.4, math.cos(err)), 0.0, turn, *GAZE]), float(np.hypot(*d))
    turn = float(np.clip(2.5 * err, -wmax, wmax))
    if abs(err) > 0.7:
        return np.array([0.0, 0.0, turn, *GAZE]), float(np.hypot(*d))
    return np.array([vmax * max(0.4, math.cos(err)), 0.0, float(np.clip(1.5 * err, -0.6 * wmax, 0.6 * wmax)), *GAZE]), float(np.hypot(*d))


def errand(job):
    """Wandering a cluttered room for some minutes, bumped into now and then: metres and falls."""
    policy, build, seed, seconds, *getup = job
    from .house import Floor

    b = _body(policy, build, seed, Floor(scatter=((34, (-3.1, 1.5, -2.2, 1.8)),), threshold=False), getup=getup[0] if getup else None)
    rng = np.random.default_rng(1000 + seed)
    b.place(0.8, 0.8, 0.0)
    target, metres, last = rng.uniform((-2.9, -2.0), (1.4, 1.6)), 0.0, b.state()
    next_bump, since = rng.uniform(15, 25), 0.0
    t0 = b.t
    mark, tick = last.pos[:2].copy(), b.t
    while b.t - t0 < seconds:
        cmd, dist = _towards(b, last, target)
        since += b.dt
        if dist < 0.25 or since > 60:
            target, since = rng.uniform((-2.9, -2.0), (1.4, 1.6)), 0.0
        if b.t - t0 > next_bump:
            a, v = rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 0.6)
            b.shove(v * math.cos(a), v * math.sin(a))
            next_bump += rng.uniform(15, 25)
        s = b.step(cmd)
        # ground covered from one place to the next every two seconds: the trunk sways with each step, and adding up
        # that sway would count half as much again
        if s.fell or s.down:  # (what it shifts while it is getting up is not walking)
            mark, tick = s.pos[:2].copy(), b.t
        elif b.t - tick >= 2.0:
            metres += float(np.hypot(*(s.pos[:2] - mark)))
            mark, tick = s.pos[:2].copy(), b.t
        last = s
        if b.power.dead:
            break
    return dict(metres=metres, falls=b.falls, helps=b.helps)


GETUP_WITHIN = 8.0  # s


def rise(job):
    """One robot, down once: does it get up by itself, how long does it take, and does it stay up?"""
    policy, build, seed, getup = job
    from duck import getup as G

    from .house import Floor

    b = _body(policy, build, seed, Floor(threshold=False), getup=getup)
    r, rng = b.getup, np.random.default_rng(6000 + seed)
    rug, dropped = bool(seed & 1), bool(seed & 2)
    x, y = (-1.2, -1.05) if rug else (0.9, 0.8)
    b.place(x, y, rng.uniform(-math.pi, math.pi))
    if dropped:
        q = b.env.qpos[0].copy()
        target = G.clear_joints(b.env.model, b.env.L, rng)
        q[7:] = 0.0
        q[b.env.L.actuator_qpos_adr] = target
        q[2], q[3:7] = 0.30, G.random_quat(rng, 1)[0]
        r.lay(b, q, target)
        s = b.state()
    else:
        while not r.phase and b.t < 60.0:
            if int(b.t / b.dt) % 100 == 50:
                a, v = rng.uniform(-math.pi, math.pi), rng.uniform(1.0, 2.5)
                b.shove(v * math.cos(a), v * math.sin(a))
            s = b.step([rng.uniform(0.0, 0.1), 0, 0, *GAZE])
    while r.phase == "down":
        s = b.step(np.zeros(7))
    way = G.LYING[int(G.lying(G.up_in_trunk(s.qpos[None, 3:7]))[0])]
    f0, peak, i2, hit = b.falls, np.zeros(14), np.zeros(14), 0.0
    head = b.env.L.sensor_slices["touch_head_floor"]
    while r.phase == "up":
        s = b.step(np.zeros(7))
        wind = np.abs(b.env.last_force - b.power.damping * b.env.qvel[0][b._act_dof])
        peak, i2 = np.maximum(peak, wind), i2 + wind**2 * b.dt
        hit = max(hit, float(np.linalg.norm(b.env._sens_out[0][:, head], axis=1).max()))
    seconds, helped = r.log[-1]["up"], s.helped
    if not helped:
        for _ in range(100):
            s = b.step(np.zeros(7))
    ok = not helped and b.falls == f0 and s.up > 0.9 and seconds <= GETUP_WITHIN
    return dict(way=way, how="dropped" if dropped else "shoved", on="rug" if rug else "hard floor", ok=bool(ok), seconds=float(seconds), helped=bool(helped),
                fell_again=b.falls > f0, peak=peak.round(2).tolist(), i2=i2.round(2).tolist(), head_hit=round(hit, 1), trips=b.power.trips)


def come(job):
    policy, build, seed = job
    from .house import Floor

    b = _body(policy, build, seed, Floor(rug=False, threshold=False))
    rng = np.random.default_rng(2000 + seed)
    b.place(-1.5, 0.0, rng.uniform(-math.pi, math.pi))
    a = rng.uniform(-0.5, 0.5)
    goal = np.array([-1.5 + 3.0 * math.cos(a), 3.0 * math.sin(a)])
    s, f0 = b.state(), b.falls
    while b.t < 90.0:
        cmd, dist = _towards(b, s, goal)
        if dist < 0.35:
            break
        s = b.step(cmd)
    return dict(seconds=min(b.t + 8.0 * (b.falls - f0), 90.0))


def turn(job):
    policy, build, seed = job
    b = _body(policy, build, seed)
    s = b.state()
    w = min(b.limits["wz"][1], 2.0) * (1 if seed % 2 else -1)
    done, last = 0.0, s.yaw
    while abs(done) < math.radians(165) and b.t < 30:
        s = b.step([0, 0, w, *GAZE])
        done += _wrap(s.yaw - last)
        last = s.yaw
    return dict(seconds=b.t + 8.0 * b.falls)


ASKS = [(0.0, w) for w in (-1.8, -1.2, -0.8, -0.5, -0.3, 0.3, 0.5, 0.8, 1.2, 1.8)] + [(v, 0.0) for v in (-0.1, 0.05, 0.1, 0.2, 0.3)]


def answer(job):
    """Each of ASKS from a standstill: a second to get going, then four in which what it does is held against what was asked."""
    policy, build, seed = job
    b = _body(policy, build, seed)
    out = []
    for vx, wz in ASKS:
        b.place(0, 0, 0)
        for _ in range(50):
            b.step([0, 0, 0, *GAZE])
        f0, turned = b.falls, 0.0
        for i in range(250):
            s = b.step([vx, 0, wz, *GAZE])
            if i == 49:
                p0, yaw, last = s.pos[:2].copy(), s.yaw, s.yaw
            elif i > 49:
                turned += _wrap(s.yaw - last)
                last = s.yaw
        ahead = float((s.pos[:2] - p0) @ np.array([math.cos(yaw), math.sin(yaw)]))
        got = (turned / 4.0) / wz if wz else (ahead / 4.0) / vx
        out.append(1.0 if b.falls > f0 else min(abs(got - 1.0), 1.0))
    return out


# The gate (from generation 20): everything the walk can be asked for, with the head in four places. A candidate must do at least 0.85 of what the
# published legs do of every one of them before its metres for each fall count. (Legs trained to fall less learn first to do less: one candidate of
# 2026-12-22 fell half as often as its predecessor and had all but stopped turning right, 0.2 of 1.6 rad/s with its eyes on the floor.)
# Two things are counted, for an ask that ends on the floor was not obeyed: the share of the asked pace, and the tries done without a fall. A row may be
# short in pace where the measure itself goes over in one try of four or more: generation 19's legs step back faster than 20's on 20's body, and fall doing it.
GATE = [(v, 0.0, 0.0) for v in (0.05, 0.1, 0.2, 0.3, -0.05, -0.1, -0.15)] + [(0.0, v, 0.0) for v in (0.05, -0.05, 0.1, -0.1, 0.13, -0.13)] \
    + [(0.0, 0.0, w) for w in (0.35, -0.35, 0.8, -0.8, 1.2, -1.2, 1.7, -1.7)] \
    + [(0.2, 0.0, 0.6), (0.2, 0.0, -0.6), (0.12, 0.08, 0.0), (0.12, -0.08, 0.0), (0.0, 0.08, 0.6), (0.0, 0.08, -0.6), (0.0, -0.08, 0.6), (0.0, -0.08, -0.6)]
HEADS = dict(ahead=GAZE, floor=(-0.3, -0.7, 0.0, 0.0), left=(0.0, 0.0, 1.0, 0.0), right=(0.0, 0.0, -1.0, 0.0))  # neck pitch, head pitch, head yaw, head roll
GATE_AT = 0.85


def gate(job):
    """One robot, one place of the head: of each ask in GATE, from a standstill, the share it does (of two at once, the poorer one's), and whether it fell,
    then or in the second and a half after it was told to stop."""
    policy, build, seed, head = job
    b = _body(policy, build, seed)
    look, out = HEADS[head], []
    for ask in GATE:
        b.place(0, 0, 0)
        for _ in range(50):
            b.step([0, 0, 0, *look])
        f0, turned, gone = b.falls, 0.0, np.zeros(2)
        previous = b.state()
        last, p = previous.yaw, previous.pos[:2].copy()
        for i in range(225):
            s = b.step([*ask, *look])
            if i >= 75:
                turned += _wrap(s.yaw - last)
                m = 0.5 * (s.yaw + last) if abs(s.yaw - last) < 1.0 else s.yaw
                d = s.pos[:2] - p
                gone += np.array([math.cos(m) * d[0] + math.sin(m) * d[1], -math.sin(m) * d[0] + math.cos(m) * d[1]])
            last, p = s.yaw, s.pos[:2].copy()
        for _ in range(75):  # and told to stop: does it?
            b.step([0, 0, 0, *look])
        got = np.array([*gone, turned]) / 3.0
        out.append((min(float(got[k] / ask[k]) for k in range(3) if ask[k]), int(b.falls > f0)))
    return out


def run_gate(policy: str, build: str, robots: int, workers: int, first: int = 0, against: str = "", log=print) -> dict:
    """GATE x HEADS for these legs: shares (medians over the robots), falls, and, against another's file, which asks do not pass."""
    jobs = [(str(Path(policy).resolve()), build, s, h) for h in HEADS for s in range(first, first + robots)]
    with mp.get_context("spawn").Pool(workers) as pool:
        R = np.array(pool.map(gate, jobs, chunksize=1)).reshape(len(HEADS), robots, len(GATE), 2)
    share = np.median(R[..., 0], axis=1)
    name = lambda a: " ".join(f"{v:+g}{u}" for v, u in zip(a, ("ahead", "left", "turn")) if v)
    out = dict(policy=str(policy), build=build, robots=robots, first=first, asks=[list(a) for a in GATE], heads=list(HEADS), share=share.round(3).tolist(), falls=int(R[..., 1].sum()), of=int(R[..., 1].size))
    fell = {f"head {h}, {name(GATE[j])}": int(R[i, :, j, 1].sum()) for i, h in enumerate(HEADS) for j in range(len(GATE)) if R[i, :, j, 1].sum()}
    out["fell"] = fell
    if fell:
        log(f"  falls: {fell}")
    if against:
        ref = np.array(json.loads(Path(against).read_text())["share"])
        ratio = np.minimum(share, 1.0) / np.clip(ref, 0.05, 1.0)
        them = json.loads(Path(against).read_text())
        short = [(i, j) for i, j in np.argwhere(ratio < GATE_AT)]
        row = lambda h, j, f: sum(f.get(f"head {q}, {name(GATE[j])}", 0) for q in HEADS)  # falls in this ask, wherever the head is
        excused = [(i, j) for i, j in short if row(None, j, them.get("fell", {})) >= 0.25 * len(HEADS) * them["robots"] and row(None, j, fell) <= 0.05 * len(HEADS) * robots]
        text = lambda ij: (list(HEADS)[ij[0]], name(GATE[ij[1]]), round(float(share[ij[0], ij[1]]), 2), round(float(ref[ij[0], ij[1]]), 2))
        bad = [text(x) for x in short if x not in excused]
        out.update(passes=not bad, short=bad, excused=[text(x) for x in excused], worst=float(ratio.min()), done=1 - out["falls"] / out["of"], theirs_done=1 - them["falls"] / them["of"])
        log(f"  the gate: {'PASSES' if not bad else f'does NOT pass, {len(bad)} of {ratio.size} asks short'}; poorest ask {ratio.min():.2f} of what the other legs do (at least {GATE_AT}); done without a fall {100 * out['done']:.1f}% of {out['of']} tries, the other {100 * out['theirs_done']:.1f}%")
        for h, a, x, y in sorted(bad, key=lambda r: r[2] / max(r[3], 0.05))[:14]:
            log(f"     head {h:6s} {a:24s} {x:5.2f} of what was asked, the other {y:.2f}")
        for h, a, x, y in out["excused"]:
            log(f"     (head {h:6s} {a:24s} {x:5.2f} of what was asked, the other {y:.2f}, and falls in one try of four or more)")
    log("  " + "; ".join(f"{h}: " + " ".join(f"{v:.2f}" for v in share[i]) for i, h in enumerate(HEADS)))
    return out


def strip(job):
    policy, build, seed = job
    from .house import Floor, THRESHOLD

    b = _body(policy, build, seed, Floor())
    rng = np.random.default_rng(3000 + seed)
    aim = rng.uniform(-0.17, 0.17)  # within ten degrees of square
    b.place(THRESHOLD["x"] - 0.6, rng.uniform(-2.0, 0.0), aim)
    s = b.state()
    while b.t < 60.0:
        s = b.step([b.limits["vx"][1], 0, float(np.clip(1.5 * _wrap(aim - s.yaw), -0.6, 0.6)), *GAZE])
        if s.pos[0] > THRESHOLD["x"] + 0.2:
            return dict(seconds=min(b.t + 8.0 * b.falls, 60.0), over=1)
    return dict(seconds=60.0, over=0)


SHOVES = (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0, 2.4)


def shove(job):
    """One robot, one shove of each size (each from a fresh start), standing or walking: which ones knocked it over."""
    policy, build, seed, walking = job
    b = _body(policy, build, seed)
    rng = np.random.default_rng(4000 + seed)
    out = []
    for v in SHOVES:
        b.place(0, 0, 0)
        cmd = [0.1 if walking else 0.0, 0, 0, *GAZE]
        for _ in range(100 + int(rng.integers(0, 40))):
            b.step(cmd)
        f0, a = b.falls, rng.uniform(-math.pi, math.pi)
        b.shove(v * math.cos(a), v * math.sin(a))
        for _ in range(125):
            b.step(cmd)
        out.append(int(b.falls > f0))
    return out


def living(job):
    """Four minutes of a home day (a quarter of it walking): the heat in the hottest leg servo."""
    policy, build, seed = job
    b = _body(policy, build, seed)
    rng = np.random.default_rng(5000 + seed)
    cmd = np.zeros(7)
    legs, sv = np.r_[0:5, 9:14], b.power.servo
    acc, n = np.zeros(14), 0
    for i in range(int(240 / b.dt)):
        t = i * b.dt
        if i % 75 == 0:
            cmd[3:7] = [rng.uniform(-0.2, 0.5), rng.uniform(-0.3, 0.3), rng.uniform(-0.9, 0.9), 0.0]
        walk = (t % 40) > 30
        cmd[:3] = [0.12, 0.0, 0.3 * math.sin(t / 5)] if walk else [0, 0, 0]
        b.step(cmd)
        if b.env.last_force is not None:
            wind = b.env.last_force - b.power.damping * b.env.qvel[0][b._act_dof]
            acc += (wind / sv.kt) ** 2 * sv.r_ohm
            n += 1
    return dict(heat=float((acc / n)[legs].max()))


def stroll(job):
    """A minute of straight walking on a hard floor: battery per metre, how the feet land, how the head shakes."""
    policy, build, seed = job
    b = _body(policy, build, seed)
    cmd = np.array([min(b.limits["vx"][1], 0.15), 0, 0, *GAZE])
    down = np.ones(2, dtype=bool)
    vz, hits, shake, R0, dist = np.zeros(2), [], [], None, 0.0
    for i in range(3000):
        s = b.step(cmd)
        v, contact = b.env.last_feet
        z = np.array([v[2], v[5]])
        if i > 100 and not s.fell:
            for k in range(2):
                if contact[k] and not down[k]:
                    hits.append(max(-z[k], -vz[k], 0.0))
            R = b._data.site_xmat[b._head].reshape(3, 3).copy()
            if R0 is not None:
                c = (np.trace(R0.T @ R) - 1) / 2
                shake.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))) / b.dt)
            R0 = R
            dist += float(s.vel @ np.array([math.cos(s.yaw), math.sin(s.yaw)])) * b.dt
        else:
            R0 = None
        down, vz = contact.astype(bool), z
        if i == 100:
            wh0, t0 = b.power.wh_used, b.t
    wh = b.power.wh_used - wh0 - b.power.battery.electronics_w * (b.t - t0) / 3600.0
    return dict(wh_100m=100.0 * wh / max(dist, 0.5), footfall=100.0 * float(np.mean(hits)) if hits else 0.0, shake=float(np.sqrt(np.mean(np.square(shake)))))


# ---- what people ask for (generation 18 on)

COURSES = (  # the plan, and how narrow the way is
    ("ring coffee_table 1 left", "clear"), ("ring coffee_table 1 right", "toys"), ("ring coffee_table 2", "clear"), ("ring coffee_table 1 left", "somebody"),
    ("ring goal 1 right", "clear"), ("ring coffee_table 1 left", "toys"), ("ring coffee_table 1", "clear"), ("ring rug 1 left", "clear"),
)
NARROW = {("toys", "coffee_table"), ("somebody", "coffee_table"), ("clear", "goal"), ("clear", "rug")}


def _asked(gen: int, seed: int, floor, people=()):
    """That generation's robot in the house, with everything it knows of it, its camera a little out, and nobody's brain.
    (QUARK_TRIAL_SWING="2:assets/body_kick_v1.json": with the real kick, whatever its generation has.)"""
    import dataclasses

    from . import grow
    from .house import furnish
    from .mind.decider import Track
    from .world import World

    class Trial:
        id = "trial"

    Trial.floor = floor
    g = grow.BY_GEN[gen]
    q = grow.make_quark(dataclasses.replace(g, notebook=False), Trial, seed, soc=0.9)
    rng = np.random.default_rng(8000 + seed)
    q.senses.camera_off = (float(np.clip(rng.normal(1.0, 0.03), 0.93, 1.07)), float(np.clip(rng.normal(0.0, 0.015), -0.035, 0.035)))
    w = World(seed=seed)
    furnish(w, floor)
    for p in people:
        w.add(p)
    d = q.decider
    d.cfg.update(avoid=1.0, cliff=1.0)
    if os.environ.get("QUARK_TRIAL_SWING"):
        from .kick import Kicker

        much, table = os.environ["QUARK_TRIAL_SWING"].split(":")
        d.cfg["swing"], q.body.kick = float(much), Kicker(table, seed)
        q.body.kick.belongs(q.body.made_with["policy"])
        q.body.kick.fit(q.body)
    q.body.fresh_start = q.body.fresh_start or os.environ.get("QUARK_FRESH_START") == "1"
    for k, o in enumerate(w.obstacles):
        d.tracks[f"{o.kind}{k}"] = Track(f"{o.kind}{k}", "obstacle", o.kind, np.asarray(o.pos, dtype=float).copy(), 0.1, -100.0, 0.0, radius=float(o.radius), box=tuple(o.box),
                                         solid=o.solid, stop=o.stop)
    return q, w, rng


def _carry_out(q, w, text: str, at, seconds: float) -> dict:
    """Give it a plan and watch: where it and the ball went, what it said of it."""
    from .mind import plan as P

    b, d = q.body, q.decider
    b.place(*at)
    w.t = b.t
    s, f0, begun, over, path, balls, still, n, at_once = b.state(), b.falls, None, None, [], [], 0.0, 0, 0
    while begun is None or b.t - begun < seconds:
        w.step(b.dt, s.pos, s.yaw, s.vel)
        if b.has_ball:
            z = b.ball_state()
            w.ball.pos[:], w.ball.vel[:], w.ball.height = z[:2], z[7:9], float(z[2])
            still = still + b.dt if float(np.hypot(*z[7:9])) < 0.02 else 0.0
        s = b.step(d.step(q.senses.perceive(w, s, b.head_rate(), walking=abs(b.command[0]) > 0.03), s).command)
        n += 1
        if n == round(1.3 / b.dt):
            at_once = b.falls - f0  # (toppled as it was set down)
        if begun is None:
            if n == 15:  # a moment to stand, and then the plan
                got = P.parse(text, lambda i: d.plan.known(d, i))
                if got["bad"]:
                    raise ValueError(f"{text}: {got['bad']}")
                d.do(got["steps"], w.t)
                begun = b.t
            continue
        path.append(s.pos[:2].copy())
        if b.has_ball:
            balls.append((*w.ball.pos, still))
        if d.report is not None:
            over = over or b.t
            if not b.has_ball or still >= 0.5 or b.t - over > 3.0:  # (the ball is given a moment to lie still, wherever it is)
                break
    return dict(path=np.array(path), balls=np.array(balls), seconds=(over or b.t) - begun, falls=b.falls - f0, at_once=at_once, bumps=w.bumps, report=d.report)


def winding(path, middle) -> float:
    """How far round a point a path goes, degrees: + anticlockwise."""
    p = np.asarray(path) - np.asarray(middle)
    a = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
    return math.degrees(float(a[-1] - a[0]))


def asks_circle(job):
    gen, seed = job
    from .house import COFFEE_TABLE, Floor, GOAL_SPOT, RUG
    from .world import Person

    text, how = COURSES[seed % len(COURSES)]
    what, rng = text.split()[1], np.random.default_rng(9000 + seed)
    (x, y), (hx, hy) = COFFEE_TABLE
    put = people = ()
    if how == "toys":  # one on each side, 40 to 45 cm from the table's edge: about 36 cm to pass through, with feet 25 cm apart
        r = lambda a: rng.uniform(-a, a)
        put = (("block", x + r(0.3), y - hy - rng.uniform(0.40, 0.45)), ("block", x + r(0.3), y + hy + rng.uniform(0.40, 0.45)),
               ("car", x - hx - rng.uniform(0.40, 0.45), y + r(0.2)), ("ball", x + hx + rng.uniform(0.40, 0.45), y + r(0.2)))
    if how == "somebody":  # (not between the table and the sofa: there they would shut the only way)
        a = rng.uniform(-0.5, math.pi + 0.5)
        people = (Person("sam", "Sam", "adult", (x + (hx + 0.42) * math.cos(a), y + (hy + 0.42) * math.sin(a))),)
    q, w, rng = _asked(gen, seed, Floor(put=put, goal=GOAL_SPOT if what == "goal" else None), people)
    while True:
        at = rng.uniform(-2.2, 0.9), rng.uniform(-1.75, 1.5)
        if q.body._lumps.clear(*at) and all(np.hypot(*(p.pos - at)) > 0.6 for p in people):
            break
    r = _carry_out(q, w, text, (*at, rng.uniform(-math.pi, math.pi)), 260.0)
    middle = dict(coffee_table=(x, y), goal=GOAL_SPOT, rug=((RUG[0] + RUG[1]) / 2, (RUG[2] + RUG[3]) / 2))[what]
    laps, turned = float((text.split() + ["1"])[2]), winding(r["path"], middle) if len(r["path"]) else 0.0
    way = 1 if text.endswith("left") else -1 if text.endswith("right") else 0
    round_ = (abs(turned) if not way else way * turned) >= 343.0 * laps  # (its own reckoning stops it at 345)
    return dict(ok=bool(round_ and r["falls"] == 0), round=bool(round_), falls=r["falls"], at_once=r["at_once"], bumps=r["bumps"], seconds=round(r["seconds"], 1), degrees=round(turned), text=text, how=how,
                narrow=(how, what) in NARROW, said=r["report"][1] if r["report"] else "")


def asks_goal(job):
    gen, seed = job
    from .house import Floor, GOAL_SPOT, in_goal

    rng = np.random.default_rng(9500 + seed)
    while True:
        ball = float(rng.uniform(-2.2, 0.85)), float(rng.uniform(-1.75, 1.4))
        q, w, r_ = _asked(gen, seed, Floor(ball=ball, goal=GOAL_SPOT))
        if q.body._lumps.clear(*ball, 0.1):
            break
    while True:
        at = rng.uniform(-2.2, 0.8), rng.uniform(-1.75, 1.5)
        if q.body._lumps.clear(*at) and math.hypot(at[0] - ball[0], at[1] - ball[1]) > 0.4:
            break
    r = _carry_out(q, w, "push goal", (*at, rng.uniform(-math.pi, math.pi)), 80.0)
    b = r["balls"]
    done = np.array([in_goal(GOAL_SPOT, p) and p[2] >= 0.5 for p in b]) if len(b) else np.zeros(1, dtype=bool)
    t = 0.02 * (int(np.argmax(done)) + 1) if done.any() else None
    scored = bool(done[-1] and t <= 78.0)  # (75 s, and the ball's rolling out)
    return dict(ok=bool(scored and r["falls"] == 0), scored=scored, seconds=None if t is None else round(t, 1), falls=r["falls"], at_once=r["at_once"], ball=[round(v, 2) for v in ball], start=[round(float(v), 2) for v in at],
                end=[round(float(v), 2) for v in b[-1, :2]] if len(b) else None, said=r["report"][1] if r["report"] else "")


def run_asks(gen: int, robots: int = 24, workers: int = 6, first: int = 0, log=print) -> dict:
    with mp.get_context("spawn").Pool(workers) as pool:
        a, b = pool.map_async(asks_circle, [(gen, s) for s in range(first, first + robots)], chunksize=1), pool.map_async(asks_goal, [(gen, s) for s in range(first, first + robots)], chunksize=1)
        C, G = a.get(), b.get()
    pc = lambda rows, k="ok": round(100.0 * sum(r[k] for r in rows) / max(len(rows), 1), 1)
    med = lambda rows: round(float(np.median([r["seconds"] for r in rows if r["ok"]] or [0.0])), 1)
    tight = [r for r in C if r["narrow"]]
    out = dict(gen=gen, robots=robots, first=first, measures=dict(asks_circle_percent=pc(C), asks_goal_percent=pc(G)),
               detail=dict(circle=dict(easy=pc([r for r in C if not r["narrow"]]), narrow=pc(tight), round_but_fell=sum(r["round"] and not r["ok"] for r in C), falls=sum(r["falls"] for r in C),
                                       bumps=sum(r["bumps"] for r in C), median_s=med(C)),
                           goal=dict(scored_after_a_fall=sum(r["scored"] and not r["ok"] for r in G), falls=sum(r["falls"] for r in G), within_60_s=pc([dict(k=r["ok"] and r["seconds"] <= 60.0) for r in G], "k"), median_s=med(G))),
               circles=C, goals=G)
    for k, v in out["measures"].items():
        log(f"  {k:20s} {v:6.1f} {ASK_MEASURES[k][1]} {ASK_MEASURES[k][2]}")
    log(f"  {out['detail']}")
    for r in C + G:
        if not r["ok"]:
            log("   ", {k: v for k, v in r.items() if k not in ("ok", "narrow")})
    return out


# ---- the kick (generation 19 on): quark/kick.py

def kick(job):
    """One kick, from the moment it is asked: the ball half a metre to two metres off, sent any way. ``shot``: metres from the goal's line, to be sent into it."""
    policy, build, seed, table, getup, speed, shot = job
    from .kick import Kicker

    speed = speed or Kicker.speed_for(1.3 * (shot + 0.15) + 0.2)  # (a shot: with some to spare, as quark/mind/skills.py has it)
    from .house import _SOLID, GOAL_HALF, GOAL_SPOT, Floor, in_goal

    rng = np.random.default_rng(12_000 + seed)
    while True:
        dist, a = rng.uniform(0.5, 1.4 if shot else 2.0), rng.uniform(-math.pi, math.pi)
        ball = (float(rng.uniform(-2.0, 1.2)), float(rng.uniform(-0.7, 1.5)))
        if shot:  # from up to 25 degrees either side of straight in front
            b_ = rng.uniform(-0.44, 0.44)
            ball = (GOAL_SPOT[0] - GOAL_HALF[0] - shot * math.cos(b_), GOAL_SPOT[1] + shot * math.sin(b_))
        at = (ball[0] + dist * math.cos(a), ball[1] + dist * math.sin(a))
        if all(o.gap(ball) > 0.5 for o in _SOLID) and all(o.gap(at) > 0.25 for o in _SOLID) and not (shot and at[0] > GOAL_SPOT[0] - GOAL_HALF[0] - 0.3):
            break
    way = math.atan2(GOAL_SPOT[1] - ball[1], GOAL_SPOT[0] - ball[0]) if shot else rng.uniform(-math.pi, math.pi)
    b = _body(policy, build, seed, Floor(ball=ball, rug=False, threshold=False, goal=GOAL_SPOT if shot else None), getup=getup, kick=table)
    b.place(*at, rng.uniform(-math.pi, math.pi))
    for _ in range(50):
        b.step(np.zeros(7))
    while b.getup and b.getup.phase:  # (one in a hundred topples as it is set down: it is asked when it stands)
        b.step(np.zeros(7))
    k, t0, f0 = b.kick, b.t, b.falls
    k.ask(b, way, speed, ball=b.ball_state()[:2] + rng.normal(0, 0.05, 2))  # (it knows from across the room where the ball is, to 5 cm)
    hit, swung, fell_in, r = None, False, "", dict(err=None, go=None)
    while b.t - t0 < 45.0:
        phase, f1 = k.phase, b.falls
        swing = phase == "swing"
        b.step(np.r_[np.zeros(3), k.look] if swing else np.zeros(7))
        fell_in = fell_in or (phase or "after" if b.falls > f1 else "")
        z = b.ball_state()
        go = math.hypot(*z[7:9])
        if hit is None and go > 0.05:
            hit, swung = b.t, swing
        if hit is not None and r["go"] is None and b.t - hit > 0.14:
            r = dict(err=math.degrees(_wrap(math.atan2(z[8], z[7]) - way)), go=go)
        if not k.phase and (hit is None or b.t - hit > (1.0 if not shot else 6.0) or (shot and go < 0.02 and b.t - hit > 0.5)):
            break
    z = b.ball_state()
    return dict(seed=seed, speed=speed, shot=shot, struck=bool(swung and r["go"] is not None), early=hit is not None and not swung, how=k.log[-1]["how"] if k.log else "",
                looks=k.looks, seconds=(hit or b.t) - t0, falls=b.falls - f0, fell_in=fell_in, goal=bool(shot and in_goal(GOAL_SPOT, z)), foot=k.foot, **r)


def run_kicks(policy: str, table: str, build: str, getup: str | None, robots: int, workers: int, first: int = 0, speeds=(0.9,), log=print) -> dict:
    P = (str(Path(policy).resolve()), build)
    Q = (str(Path(table).resolve()), str(Path(getup).resolve()) if getup else None)
    jobs = [(*P, s, *Q, v, 0.0) for v in speeds for s in range(first, first + robots)] + [(*P, s, *Q, 0.0, d) for d in (1.0, 2.0) for s in range(first, first + robots)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(kick, jobs, chunksize=1)
    return kick_summary(rows, table, robots, first, speeds, log)


def kick_summary(rows: list, table: str, robots: int, first: int, speeds, log=print) -> dict:
    free = [r for r in rows if not r["shot"]]
    hit = [r for r in free if r["struck"]]
    pc = lambda rs, f: 100.0 * float(np.mean([bool(f(r)) for r in rs])) if rs else 0.0
    rms = lambda rs: float(np.sqrt(np.mean([min(abs(r["err"]), 90.0) ** 2 for r in rs]))) if rs else 90.0
    out = dict(table=str(table), robots=robots, first=first, measures=dict(
        kick_aim_deg=rms(hit), kick_speed_pct=100.0 * float(np.mean([abs(r["go"] / r["speed"] - 1.0) for r in hit])) if hit else 100.0, kick_struck_pct=pc(free, lambda r: r["struck"]),
        kick_falls_pct=pc(rows, lambda r: r["falls"]), kick_s=float(np.median([r["seconds"] for r in hit])) if hit else 45.0,
        kick_goal_1m_pct=pc([r for r in rows if r["shot"] == 1.0], lambda r: r["goal"] and not r["falls"]), kick_goal_2m_pct=pc([r for r in rows if r["shot"] == 2.0], lambda r: r["goal"] and not r["falls"])),
        detail={f"{v:g} m/s": dict(struck=round(pc([r for r in free if r["speed"] == v], lambda r: r["struck"]), 1), aim_rms=round(rms([r for r in hit if r["speed"] == v]), 1),
                                   aim_median=round(float(np.median([abs(r["err"]) for r in hit if r["speed"] == v] or [90.0])), 1),
                                   got=[round(float(q), 2) for q in np.percentile([r["go"] for r in hit if r["speed"] == v] or [0.0], [10, 50, 90])],
                                   falls=round(pc([r for r in free if r["speed"] == v], lambda r: r["falls"]), 1)) for v in speeds}
        | dict(left_foot_rms=round(rms([r for r in hit if r["foot"] > 0]), 1), right_foot_rms=round(rms([r for r in hit if r["foot"] < 0]), 1), touched_before=round(pc(rows, lambda r: r["early"]), 1)), rows=rows)
    for k, v in out["measures"].items():
        log(f"  {k:18s} {v:7.1f} {KICK_MEASURES[k][1]:4s} {KICK_MEASURES[k][2]}")
    log(f"  {out['detail']}")
    return out


def _half(rows) -> float:
    """The shove that knocks it over half the time: a logistic curve through every try."""
    x = np.repeat(SHOVES, len(rows)).astype(float)
    y = np.array(rows).T.reshape(-1).astype(float)
    best = (1e9, 1.0)
    for m in np.linspace(0.2, 4.0, 191):
        for k in (3.0, 5.0, 8.0, 12.0):
            p = np.clip(1 / (1 + np.exp(-k * (x - m))), 1e-4, 1 - 1e-4)
            nll = -float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
            best = min(best, (nll, float(m)))
    return best[1]


def run(policy: str, build: str = "home_12v", robots: int = 24, workers: int = 10, minutes: float = 8.0, log=print, first: int = 0, getup: str | None = None,
        falls: int = 200) -> dict:
    policy = str(Path(policy).resolve())
    P = [(policy, build, s) for s in range(first, first + robots)]
    out = dict(policy=policy, build=build, robots=robots, first=first, minutes=minutes)
    with mp.get_context("spawn").Pool(workers) as pool:
        jobs = {
            "errand": pool.map_async(errand, [(*p, 60.0 * minutes) for p in P], chunksize=1),
            "come": pool.map_async(come, P), "turn": pool.map_async(turn, P), "strip": pool.map_async(strip, P),
            "stand": pool.map_async(shove, [(*p, False) for p in P]), "walk": pool.map_async(shove, [(*p, True) for p in P]),
            "answer": pool.map_async(answer, P[:16], chunksize=1), "living": pool.map_async(living, P[:8]), "stroll": pool.map_async(stroll, P[:12]),
        }
        if getup:
            getup = str(Path(getup).resolve())
            jobs["rise"] = pool.map_async(rise, [(policy, build, s, getup) for s in range(first, first + falls)], chunksize=2)
            jobs["errand_getup"] = pool.map_async(errand, [(*p, 60.0 * minutes, getup) for p in P], chunksize=1)
        r = {k: v.get() for k, v in jobs.items()}
    metres, falls = sum(x["metres"] for x in r["errand"]), sum(x["falls"] for x in r["errand"])
    st, wk = _half(r["stand"]), _half(r["walk"])
    out["measures"] = {
        "metres_per_fall": metres / (falls + 0.5),  # half a fall is counted in advance, so that none is not infinity
        "come_s": float(np.mean([x["seconds"] for x in r["come"]])),
        "turn_s": float(np.mean([x["seconds"] for x in r["turn"]])),
        "strip_s": float(np.mean([x["seconds"] for x in r["strip"]])),
        "missed_pct": 100.0 * float(np.mean(r["answer"])),
        "shove_ms": 0.5 * (st + wk),
        "heat_w": float(np.mean([x["heat"] for x in r["living"]])),
        "wh_100m": float(np.mean([x["wh_100m"] for x in r["stroll"]])),
        "footfall_cms": float(np.mean([x["footfall"] for x in r["stroll"]])),
        "head_shake_dps": float(np.mean([x["shake"] for x in r["stroll"]])),
    }
    out["detail"] = dict(metres=round(metres), falls=falls, strip_over=sum(x["over"] for x in r["strip"]), shove_standing=st, shove_walking=wk,
                         missed={f"{v:g} m/s" if v else f"{w:g} rad/s": round(float(x), 2) for (v, w), x in zip(ASKS, np.mean(r["answer"], axis=0))})
    for k, v in out["measures"].items():
        log(f"  {k:16s} {v:8.2f} {MEASURES[k][1]:6s} {MEASURES[k][2]}")
    log(f"  {out['detail']}")
    if getup:
        out["getup"] = getup_summary(getup, r["rise"], r["errand_getup"])
        for k, v in out["getup"]["measures"].items():
            log(f"  {k:16s} {v:8.2f} {GETUP_MEASURES[k][1]:6s} {GETUP_MEASURES[k][2]}")
        log(f"  {out['getup']['detail']}")
    return out


def getup_summary(policy: str, rows: list, errands: list) -> dict:
    from duck.getup import wilson

    def share(rs):
        k, n = sum(x["ok"] for x in rs), len(rs)
        lo, hi = wilson(k, n)
        return dict(up=k, of=n, percent=round(100.0 * k / n, 1), low=round(100 * lo, 1), high=round(100 * hi, 1))

    good = [x["seconds"] for x in rows if x["ok"]]
    metres, helps, falls = (sum(x[k] for x in errands) for k in ("metres", "helps", "falls"))
    by = {f"{key}: {v}": share([x for x in rows if x[key] == v]) for key in ("way", "how", "on") for v in sorted({x[key] for x in rows})}
    return dict(policy=policy, measures=dict(getup_percent=100.0 * len(good) / len(rows), getup_s=float(np.median(good)) if good else 0.0,
                                             metres_per_help=metres / (helps + 0.5)),
                detail=dict(all=share(rows), by=by, metres=round(metres), falls=falls, helps=helps), rows=rows)


def compare(now: dict, ref: dict) -> dict:
    x = {}
    for k, (sign, _u, _w) in MEASURES.items():
        a, b = now["measures"].get(k), ref["measures"].get(k)
        if a and b:
            x[k] = float(np.clip((a / b) ** sign, 0.25, 4.0))
    return dict(x={k: round(v, 3) for k, v in x.items()}, legs_x=round(float(np.exp(np.mean(np.log(list(x.values()))))), 3))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default=str(ROOT / "assets" / "body_walk_v6.onnx"))
    p.add_argument("--build", default="home_12v")
    p.add_argument("--robots", type=int, default=24)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--out", default="")
    p.add_argument("--whole", action="store_true", help="with --getup: the walking trials too are run on the whole robot of generation 17 (parts that touch, "
                   "getting up on), instead of on the walker's simpler model. A fall still costs the 8 s it always did, on top of the time it takes")
    p.add_argument("--steer", action="store_true", help="it steers by quark/steer.py (generation 19 on); without it, as generations up to 18 do")
    p.add_argument("--roll-out", type=float, default=None, help="degrees: how far outwards the hips may be told to roll (generation 17: 15)")
    p.add_argument("--final", action="store_true", help="the seeds kept back from every experiment: for the published figure only")
    p.add_argument("--sealed", action="store_true", help="the final seeds from generation 19 on (see SEALED): once, when nothing is being changed any more")
    p.add_argument("--against", default="")
    p.add_argument("--getup", default="", help="a getting-up policy (ONNX): adds getup_percent, getup_s and metres_per_help")
    p.add_argument("--falls", type=int, default=200, help="how many ways of lying getup_percent is measured from")
    p.add_argument("--fill", nargs="*", help="result files from before missed_pct was measured: measure it for their policies and write it in")
    p.add_argument("--asks", type=int, default=0, metavar="GEN", help="only the two trials of what people ask for (round the table; the ball in the goal), for this generation")
    p.add_argument("--kick", default="", metavar="TABLE", help="only the kick's trials, with this table of swings (assets/body_kick_v1.json)")
    p.add_argument("--fresh-start", action="store_true", help="the robot looks at itself when it is set down, as from generation 20 on (quark/body.py): for every trial, --asks too")
    p.add_argument("--gate", action="store_true", help="only the gate: every ask of the walk with the head in four places, each at least 0.85 of what the legs of --against do (a file "
                   "written by --gate --out)")
    p.add_argument("--as-built", default="", metavar="WAY", help="robots as people build them (quark/built.py WAYS: jig, built, ...), on the floors and at the charge of each trial")
    p.add_argument("--touch", default="", help="load: no foot switches (quark/body.py)")
    p.add_argument("--delay", default="", metavar="MS", help="a steady delay from feeling to obeying, as from generation 20 on: 20 (quark/body.py; --as-built has its own)")
    p.add_argument("--one-switch", action="store_true", help="getting up hands over without both foot switches as well, as from generation 20 on")
    p.add_argument("--straight-ball", action="store_true", help="with --kick: the ball rolls straight, as from generation 20 on")
    p.add_argument("--speeds", type=float, nargs="+", default=[0.6, 0.9, 1.2, 1.5], help="with --kick: the speeds asked for")
    a = p.parse_args()
    first = SEALED if a.sealed else FINAL if a.final else 0
    if a.steer:
        os.environ["QUARK_TRIAL_STEER"] = os.environ["QUARK_STEER"] = "1"  # (these trials' own steering, and the decider's in --asks)
    if a.fresh_start:
        os.environ["QUARK_FRESH_START"] = "1"
    for name, v in (("QUARK_BUILT", a.as_built), ("QUARK_TOUCH", a.touch), ("QUARK_DELAY_MS", a.delay), ("QUARK_ONE_SWITCH", "1" if a.one_switch else "")):
        if v:
            os.environ[name] = v
    if a.gate:
        if a.roll_out is not None:
            os.environ["QUARK_ROLL_OUT"] = str(a.roll_out)
        r = run_gate(a.policy, a.build, a.robots, a.workers, first, a.against)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(r, indent=1))
        return
    if a.asks:
        os.environ.setdefault("QUARK_NEXT", "1")  # (also a generation that is still being built)
        r = run_asks(a.asks, a.robots, min(a.workers, 6), first)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(r, indent=1))
        return
    if a.whole and a.getup:
        os.environ["QUARK_GETUP"] = str(Path(a.getup).resolve())
    if a.roll_out is not None:
        os.environ["QUARK_ROLL_OUT"] = str(a.roll_out)  # for every trial's robot, in every worker
    if a.straight_ball:
        os.environ["QUARK_STRAIGHT_BALL"] = "1"
    if a.kick:
        r = run_kicks(a.policy, a.kick, a.build, a.getup or None, a.robots, a.workers, first, tuple(a.speeds))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(r, indent=1))
        return
    for f in a.fill or []:
        d = json.loads(Path(f).read_text())
        with mp.get_context("spawn").Pool(a.workers) as pool:
            r = np.array(pool.map(answer, [(d["policy"], d["build"], s) for s in range(d.get("first", 0), d.get("first", 0) + 16)], chunksize=1))
        d["measures"]["missed_pct"] = 100.0 * float(r.mean())
        d["detail"]["missed"] = {f"{v:g} m/s" if v else f"{w:g} rad/s": round(float(x), 2) for (v, w), x in zip(ASKS, r.mean(axis=0))}
        ref = ROOT / "runs" / "trials" / ("gen15_final.json" if d.get("first") else "gen15.json")
        if ref.exists() and "missed_pct" in json.loads(ref.read_text())["measures"]:
            d.update(compare(d, json.loads(ref.read_text())))
        Path(f).write_text(json.dumps(d, indent=1))
        print(f, round(d["measures"]["missed_pct"], 1), d.get("legs_x"), d["detail"]["missed"], flush=True)
    if a.fill:
        return
    a.against = a.against or str(ROOT / "runs" / "trials" / ("gen15_sealed.json" if a.sealed else "gen15_final.json" if a.final else "gen15.json"))
    r = run(a.policy, a.build, a.robots, a.workers, a.minutes, first=first, getup=a.getup or None, falls=a.falls)
    if Path(a.against).is_file():
        r.update(compare(r, json.loads(Path(a.against).read_text())))
        print("  times generation 15:", r["x"], "\n  LEGS", r["legs_x"], "x")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
