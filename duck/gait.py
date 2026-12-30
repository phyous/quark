"""Reference gaits the servos can follow.

Upstream's reference motions (duck/refmotion.py) step every 0.27 s and ask the swing foot to rise
44 mm and come down again in 0.16 s, from a deep crouch (knees at 78 degrees). The knee would
have to turn at about 8.7 rad/s; the servo's top speed is 5.2. A policy trained on them settles
for a shuffle that lifts the sole about 9 mm: enough for a lab floor, not for a rug edge (5 mm
trips it one time in three) or a door strip (11 mm: never crossed). The crouch is also where
the knee servos' heat comes from.

This module rebuilds every reference gait with a slower cadence, a longer swing, a lift the
servo has time for, and a taller stance:

1. forward kinematics of upstream's frames gives each foot's path relative to the trunk;
2. the stance part is kept in shape but stretched so the body still moves at the commanded
   speed with the longer step time; the trunk's side-to-side sway is scaled up for the longer
   time on one foot; the feet are set further below the trunk (straighter legs);
3. the swing part is a smooth move from lift-off to touch-down with a raised-cosine lift;
4. inverse kinematics (five joints per leg: foot position, pitch and yaw) turns the paths back
   into joint angles; velocities are differences; contact flags follow the new timing.

The result has the same layout as upstream's table (40 numbers per frame), so the imitation
reward, the observation's gait phase and the GPU task logic take it unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from . import model as M
from .refmotion import PolyReferenceMotion

GAITS = {
    # period s; swing share of the period per foot; lift of the sole over the floor m; how much further below the trunk
    # the feet stand m; sway gain (the trunk's side-to-side motion against upstream's); how far forward the stance is
    # moved m (the rear end of a longer stride is where the leg runs out).
    # What the leg allows (measured with the inverse kinematics below): a level sole can be raised about 25 mm from the
    # walking stance before the knee meets its 90 degree stop, and standing taller while striding makes it worse, not
    # better: a straighter knee needs far more knee speed for the same lift (9 rad/s with the feet 7 mm lower; the
    # servo tops out at 5.2). So the crouch stays for walking; these gaits buy their lift with time: a slower cadence
    # and a longer swing keep the fastest joint at about 5 rad/s.
    "high": dict(period=0.80, swing=0.40, lift=0.024, lower=0.0, sway=1.4, forward=0.010),
    "high-slow": dict(period=0.90, swing=0.42, lift=0.026, lower=0.0, sway=1.6, forward=0.012),
    # quick, low steps for going faster: at 0.27 m/s the fastest joint is asked for 6 rad/s for an instant (the 12 V
    # servo does 4.9), at 0.15 for 4.6; the 24 mm step at 0.80 s would need 12
    "swift": dict(period=0.56, swing=0.46, lift=0.017, lower=0.0, sway=1.0, forward=0.014, faster=[0.27, 0.32]),
    "high-quick": dict(period=0.72, swing=0.40, lift=0.022, lower=0.0, sway=1.3, forward=0.010),
}
LEGS = (["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle"],
        ["right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"])
REF_SLICES = (slice(0, 5), slice(11, 16))  # the legs' joint positions in a reference frame; velocities are 16 further on
KNEE_MIN = 0.35  # rad
CACHE = Path(__file__).resolve().parent.parent / "work" / "gaits"


class _Kin:
    def __init__(self):
        self.m = M.load_model("flat_terrain_backlash", 0.002)
        self.d = mujoco.MjData(self.m)
        m = self.m
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
        self.qadr = [np.array([m.jnt_qposadr[names.index(n)] for n in leg]) for leg in LEGS]
        self.dadr = [np.array([m.jnt_dofadr[names.index(n)] for n in leg]) for leg in LEGS]
        self.range = [np.array([m.jnt_range[names.index(n)] for n in leg]) for leg in LEGS]
        for r in self.range:  # the knee stays bent the way it is built to bend, and away from dead straight (where a few
            r[3, 0] = max(r[3, 0], KNEE_MIN)  # millimetres of foot height cost tens of degrees of knee)
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("foot_assembly", "foot_assembly_2")]
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def _set(self, q10):
        d, m = self.d, self.m
        d.qpos[:] = m.qpos0
        d.qpos[:3] = 0.0
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.qadr[0]] = q10[:5]
        d.qpos[self.qadr[1]] = q10[5:]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

    def feet_pose(self, q10):
        """Each foot's position and rotation relative to the base, for the ten leg angles."""
        self._set(q10)
        return [(self.d.xpos[b] - self.d.xpos[self.base], self.d.xmat[b].reshape(3, 3).copy()) for b in self.feet]

    def solve(self, q10, targets, iters: int = 40):
        """Leg angles that put each foot at its target position with the target's pitch and yaw (roll is left to the
        leg: it has no ankle roll). Damped least squares from ``q10``."""
        q = np.array(q10, dtype=np.float64)
        for _ in range(iters):
            self._set(q)
            worst = 0.0
            for k, (pos, rot) in enumerate(targets):
                b = self.feet[k]
                cur = self.d.xpos[b] - self.d.xpos[self.base]
                R = self.d.xmat[b].reshape(3, 3)
                e_rot = np.zeros(3)
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rot @ R.T).ravel())
                mujoco.mju_quat2Vel(e_rot, quat, 1.0)
                err = np.concatenate([pos - cur, e_rot[1:]])  # position, then rotation about y (pitch) and z (yaw)
                mujoco.mj_jacBody(self.m, self.d, self._jp, self._jr, b)
                J = np.vstack([self._jp[:, self.dadr[k]], self._jr[1:, self.dadr[k]]])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(5), err)
                sl = slice(0, 5) if k == 0 else slice(5, 10)
                q[sl] = np.clip(q[sl] + np.clip(dq, -0.2, 0.2), self.range[k][:, 0] + 0.02, self.range[k][:, 1] - 0.02)
                worst = max(worst, float(np.abs(err[:3]).max()))
            if worst < 2e-5:
                break
        return q, worst


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _sample(xs, vals, x):
    """Linear interpolation of rows ``vals`` given at increasing ``xs``."""
    x = np.clip(x, xs[0], xs[-1])
    i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    w = (x - xs[i]) / max(xs[i + 1] - xs[i], 1e-12)
    return (1 - w) * vals[i] + w * vals[i + 1]


def _retime_gait(kin: _Kin, frames: np.ndarray, fps: int, period: float, swing: float, lift: float, lower: float, sway: float,
                 forward: float = 0.0, xscale: float = 1.0):
    """One gait rebuilt with the new timing. Where the legs cannot reach the longer steps the commanded speed asks
    for (the fastest diagonal and turning combinations), the steps are shortened until they can."""
    best = None
    for travel, high in ((1.0, 1.0), (0.85, 1.0), (1.0, 0.85), (0.85, 0.85), (0.7, 0.85), (0.7, 0.7), (0.55, 0.7), (0.4, 0.6)):
        out, worst = _retime_once(kin, frames, fps, period, swing, lift * high, lower, sway, travel, forward, xscale)
        if best is None or worst < best[1]:
            best = (out, worst, travel, high)
        if worst < 1e-3:
            break
    return best[0], best[1]


def _retime_once(kin: _Kin, frames: np.ndarray, fps: int, period: float, swing: float, lift: float, lower: float, sway: float, travel: float,
                 forward: float = 0.0, xscale: float = 1.0):
    """One gait (n0 frames of 40) rebuilt with the new timing. Returns (n1 frames of 40, worst IK error in m)."""
    n0, n1 = frames.shape[0], int(round(period * fps))
    q0 = np.concatenate([frames[:, REF_SLICES[0]], frames[:, REF_SLICES[1]]], axis=1)
    poses = [kin.feet_pose(q) for q in q0]
    pos = np.array([[p[k][0] for k in range(2)] for p in poses])  # (n0, 2, 3)
    rot = [[p[k][1] for k in range(2)] for p in poses]
    yaw = np.array([[_yaw(rot[i][k]) for k in range(2)] for i in range(n0)])
    sway0 = pos[:, :, 1].mean(axis=1) - pos[:, :, 1].mean()  # the trunk's side-to-side motion, seen as both feet moving together
    contact = frames[:, 32:34] > 0.5
    stance_share0 = None
    plan = []
    for k in range(2):
        sw = np.nonzero(~contact[:, k])[0]
        if len(sw) == 0 or len(sw) == n0:  # this foot never (or always) leaves the ground in the reference: keep its path
            plan.append(None)
            continue
        # the swing run, possibly wrapping round the end of the period
        start = next(i for i in sw if contact[(i - 1) % n0, k])
        length = len(sw)
        centre = ((start + (length - 1) / 2.0) / n0) % 1.0
        st_idx = [(start + length + j) % n0 for j in range(n0 - length)]  # stance frames in time order, touch-down first
        sw_idx = [(start + j) % n0 for j in range(length)]
        plan.append(dict(centre=centre, st=st_idx, sw=sw_idx, share0=length / n0))
        stance_share0 = 1.0 - length / n0
    out = np.zeros((n1, frames.shape[1]))
    ph0 = np.arange(n0 + 1) / n0
    wrap = np.vstack([frames, frames[:1]])
    for i in range(n1):  # base velocities, head joints: the same at the same phase
        out[i] = _sample(ph0, wrap, i / n1)
    targets = [[None, None] for _ in range(n1)]
    new_contact = np.ones((n1, 2), dtype=bool)
    for k in range(2):
        pl = plan[k]
        if pl is None:
            for i in range(n1):
                j = int(round(i / n1 * n0)) % n0
                targets[i][k] = (pos[j, k] + np.array([0.0, 0.0, -lower]), rot[j][k])
            new_contact[:, k] = contact[0, k]
            continue
        st, sw = pl["st"], pl["sw"]
        # stance in the reference: where the foot is and how it is turned, against stance progress 0..1
        u0 = np.linspace(0.0, 1.0, len(st))
        p_st = pos[st, k] - np.stack([np.zeros(len(st)), sway0[st], np.zeros(len(st))], axis=1)
        y_st = yaw[st, k]
        p_st[:, 2] = np.median(p_st[:, 2])  # one height for the whole stance (the reference's flags call a rising foot "down")
        td, lo = p_st[0], p_st[-1]
        ratio = travel * ((1.0 - swing) * period) / (stance_share0 * n0 / fps)  # longer on the ground: further travelled under the body
        level = _rz(-y_st[len(st) // 2]) @ rot[st[len(st) // 2]][k]  # the sole as it sits in mid-stance, turned to face forward
        mid, ymid = 0.5 * (td + lo), 0.5 * (y_st[0] + y_st[-1])

        def stance(u):
            p = _sample(u0, p_st, u)
            lin = td + (lo - td) * u
            new = mid + (lin - mid) * ratio * np.array([xscale, 1.0, 1.0]) + (p - lin)
            yw = _sample(u0, y_st[:, None], u)[0]
            ylin = y_st[0] + (y_st[-1] - y_st[0]) * u
            return new, ymid + (ylin - ymid) * ratio + (yw - ylin)

        half = swing / 2.0
        for i in range(n1):
            ph = i / n1
            rel = (ph - pl["centre"] + 0.5) % 1.0 - 0.5  # phase from the middle of this foot's swing
            j = int(round(ph * n0)) % n0
            sway_now = sway * float(_sample(ph0, np.append(sway0, sway0[0])[:, None], ph)[0])
            if abs(rel) < half:  # in the air
                w = (rel + half) / swing
                (p_lo, y_lo), (p_td, y_td) = stance(1.0), stance(0.0)
                s = 0.5 - 0.5 * np.cos(np.pi * w)  # eased progress from lift-off to touch-down
                p = p_lo + (p_td - p_lo) * s
                p[2] += lift * np.sin(np.pi * w) ** 2
                yw = y_lo + (y_td - y_lo) * s
                new_contact[i, k] = False
            else:
                u = ((rel - half) % 1.0) / (1.0 - swing)
                p, yw = stance(u)
            p = p + np.array([forward, sway_now, -lower])
            targets[i][k] = (p, _rz(yw) @ level)  # the sole stays level all the way round
    q = q0[0].copy()
    worst = 0.0
    qs = np.zeros((n1, 10))
    for rounds in range(2):  # twice round the period, so the first frame is solved from its true neighbour
        for i in range(n1):
            q, e = kin.solve(q, targets[i])
            qs[i] = q
            if rounds == 1:
                worst = max(worst, e)
    vel = (np.roll(qs, -1, axis=0) - np.roll(qs, 1, axis=0)) * (fps / 2.0)
    out[:, REF_SLICES[0]], out[:, REF_SLICES[1]] = qs[:, :5], qs[:, 5:]
    out[:, 16:21], out[:, 27:32] = vel[:, :5], vel[:, 5:]
    out[:, 32:34] = new_contact
    return out, worst


class RetimedReference:
    """Same interface as PolyReferenceMotion, with the gaits of ``GAITS[name]``."""

    def __init__(self, name: str):
        prm = PolyReferenceMotion()
        g = GAITS[name]
        # upstream's gaits stop at 0.222 m/s ahead; ``faster`` adds speeds beyond it, made from that gait with longer strides
        faster = list(g.get("faster", ()))
        src = [(ix, 1.0) for ix in range(len(prm.dxs))] + [(len(prm.dxs) - 1, v / float(prm.dxs[-1])) for v in faster]
        dxs = np.concatenate([prm.dxs, faster])
        key = hashlib.sha1(json.dumps([name, g, prm.table.shape, float(np.abs(prm.table).sum())], sort_keys=True).encode()).hexdigest()[:12]
        path = CACHE / f"{name}-{key}.npz"
        if not path.exists():
            kin = _Kin()
            n1 = int(round(g["period"] * prm.fps))
            table = np.zeros((len(dxs),) + prm.table.shape[1:3] + (n1, prm.ndim))
            worst = 0.0
            for ix, (sx, xscale) in enumerate(src):
                for iy in range(table.shape[1]):
                    for it in range(table.shape[2]):
                        table[ix, iy, it], e = _retime_gait(kin, prm.table[sx, iy, it], prm.fps, g["period"], g["swing"], g["lift"], g["lower"], g["sway"],
                                                            g.get("forward", 0.0), xscale)
                        table[ix, iy, it][:, 34] *= xscale  # the base's forward speed in the reference frame
                        worst = max(worst, e)
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.npz")  # whole or not at all: many processes may build it at once
            np.savez(tmp, table=table, worst=worst)
            os.replace(tmp, path)
        z = np.load(path)
        self.table = z["table"]
        self.ik_error = float(z["worst"])
        self.name = name
        self.dxs, self.dys, self.dthetas = dxs, prm.dys, prm.dthetas
        self.dx_range, self.dy_range, self.dtheta_range = (prm.dx_range[0], float(dxs.max())), prm.dy_range, prm.dtheta_range
        self.period, self.fps = g["period"], prm.fps
        self.nb_steps_in_period = self.table.shape[3]
        self.ndim = prm.ndim

    get = PolyReferenceMotion.get


def mirrored(frames: np.ndarray) -> np.ndarray:
    """Reference frames (..., phase, 40) of the walk seen in a mirror: left and right exchanged, half a stride later."""
    leg, out = np.array([-1.0, -1.0, -1.0, 1.0, 1.0]), np.roll(frames, -(frames.shape[-2] // 2), axis=-2).copy()
    f = out.copy()
    for o in (0, 16):  # angles, speeds: left leg, neck pitch, head pitch, head yaw, head roll, two antennas, right leg
        out[..., o : o + 5], out[..., o + 11 : o + 16] = f[..., o + 11 : o + 16] * leg, f[..., o : o + 5] * leg
        out[..., o + 7 : o + 9] = -f[..., o + 7 : o + 9]
        out[..., o + 9], out[..., o + 10] = f[..., o + 10], f[..., o + 9]
    out[..., 32], out[..., 33] = f[..., 33], f[..., 32]
    out[..., [35, 37, 39]] = -f[..., [35, 37, 39]]
    return out


class EvenReference:
    """A rebuilt gait with three faults of upstream's table mended (2026-12-22):

    * it has no "straight ahead": the nearest walk to one is shown is sideways at -0.037 m/s and turning at -0.074 rad/s, whoever is asked to go straight, and a
      stand is a slow drift to the right. Here the grids of sideways speed and turning have a nought and are the same on both sides;
    * its left and right are not each other's mirror image. Here every walk is the mean of itself and the mirror image of its counterpart;
    * the trunk's turning speed stands in it per frame, a fiftieth of a radian per second, and the imitation reward (duck/env.py) compares it with radians per second:
      whatever turn is asked for, it paid for not turning. Here it is in rad/s.
    """

    DYS, DTHETAS = np.array([-0.111, -0.074, -0.037, 0.0, 0.037, 0.074, 0.111]), np.array([-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2])

    def __init__(self, name: str):
        r = RetimedReference(name)

        def between(grid, x):
            x = float(np.clip(x, grid[0], grid[-1]))
            i = int(np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2))
            w = (x - grid[i]) / (grid[i + 1] - grid[i])
            return ((i, 1.0 - w), (i + 1, w))

        def walk(dy, dth):  # (nx, phase, 40), between the four nearest
            return sum(a * b * r.table[:, i, j] for i, a in between(r.dys, dy) for j, b in between(r.dthetas, dth))

        table = np.zeros((len(r.dxs), len(self.DYS), len(self.DTHETAS), r.nb_steps_in_period, r.ndim))
        for iy, dy in enumerate(self.DYS):
            for it, dth in enumerate(self.DTHETAS):
                table[:, iy, it] = 0.5 * (walk(dy, dth) + mirrored(walk(-dy, -dth)))
        table[..., 32:34] = table[..., 32:34] > 0.5
        table[..., 37:40] *= r.fps
        self.table, self.dxs, self.dys, self.dthetas = table, r.dxs, self.DYS, self.DTHETAS
        self.dx_range, self.dy_range, self.dtheta_range = r.dx_range, (float(self.DYS[0]), float(self.DYS[-1])), (float(self.DTHETAS[0]), float(self.DTHETAS[-1]))
        self.name, self.period, self.fps, self.nb_steps_in_period, self.ndim, self.ik_error = f"{name}-even", r.period, r.fps, r.nb_steps_in_period, r.ndim, r.ik_error

    get = PolyReferenceMotion.get


def reference(name: str = ""):
    if name.endswith("-even"):
        return EvenReference(name[: -len("-even")])
    return RetimedReference(name) if name else PolyReferenceMotion()
