"""Poses the real robot cannot reach because its own parts are in the way.

The training model lets only the soles touch anything: the head passes through the trunk and the
legs through each other. A policy or a gaze controller that uses such poses looks fine in the
simulator and jams the real robot's servos. This module measures clearances with MuJoCo's own
collision routines (on the convex hulls of the model's part meshes, which errs on the safe side
for hollow shells) and turns them into limits:

    head_pitch_limit(model)    the furthest the head may pitch down, for a given neck pitch, head yaw
                               and head roll, keeping ``margin`` of air between head and trunk
    SelfCheck(model).leg_gap(qpos)   smallest distance between the two legs' parts (negative: overlapping)
"""

from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from . import model as M

HEAD = slice(5, 9)  # actuators: neck pitch, head pitch, head yaw, head roll
LEG_BODIES = (
    ["hip_roll_assembly", "left_roll_to_pitch_assembly", "knee_and_ankle_assembly", "knee_and_ankle_assembly_2", "foot_assembly"],
    ["hip_roll_assembly_2", "right_roll_to_pitch_assembly", "knee_and_ankle_assembly_3", "knee_and_ankle_assembly_4", "foot_assembly_2"],
)


class SelfCheck:
    """The task's model compiled so that two groups of parts collide with each other and nothing else does.
    (Compiled that way, not edited afterwards: MuJoCo only prepares a mesh for collision if a colliding
    shape uses it when the model is built.)"""

    def __init__(self, group_a: list[str], group_b: list[str], task: str = "flat_terrain_backlash", reach: float = 0.03,
                 skip: tuple[str, ...] = ()):
        spec = mujoco.MjSpec.from_file(str(M.build_scene_xml(task)))
        a, b = set(group_a), set(group_b)
        for g in spec.geoms:
            g.contype, g.conaffinity = 0, 0
            if g.type != mujoco.mjtGeom.mjGEOM_MESH or any(k in g.meshname for k in skip):
                continue
            body = g.parent.name
            if body in a:
                g.contype, g.conaffinity = 1, 2
            elif body in b:
                g.contype, g.conaffinity = 2, 1
            else:
                continue
            g.margin = reach / 2  # contacts are reported from this far apart, so gaps up to ``reach`` are measured
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.reach = reach

    def gap(self, qpos: np.ndarray) -> float:
        """Smallest distance between the two groups (negative: overlapping by that much; ``reach`` if further apart)."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        return min((float(c.dist) for c in d.contact[: d.ncon]), default=self.reach)


def head_check(task: str = "flat_terrain_backlash", reach: float = 0.03) -> SelfCheck:
    """Head shell against trunk shell. The antennas are left out: they are springs and bend out of the way."""
    return SelfCheck(["head_assembly"], ["trunk_assembly"], task, reach=reach, skip=("antenna",))


def leg_check(task: str = "flat_terrain_backlash") -> SelfCheck:
    return SelfCheck(LEG_BODIES[0], LEG_BODIES[1], task)


NECK = np.linspace(-0.34, 1.10, 25)
PITCH = np.linspace(-0.78, 0.78, 27)
YAW = np.linspace(-1.5, 1.5, 25)
ROLL = np.linspace(-0.5, 0.5, 5)
MARGIN = 0.010  # air kept between head and trunk, m


@functools.lru_cache(maxsize=2)
def head_gap_table(task: str = "flat_terrain_backlash") -> np.ndarray:
    """Distance between head and trunk on a grid of head commands [neck pitch, head pitch, head yaw, head roll]
    (offsets from the home pose; negative: the head is inside the trunk; capped at 4 cm). Computed once and kept
    on disk: it takes a few seconds."""
    cache = Path(tempfile.gettempdir()) / f"duck_head_gap_{task}_{len(NECK)}x{len(PITCH)}x{len(YAW)}x{len(ROLL)}.npy"
    if cache.exists():
        return np.load(cache)
    model = M.load_model(task)
    L = M.make_layout(model)
    chk = head_check(task, reach=0.04)
    home = np.asarray(L.home_qpos, dtype=np.float64)
    adr = np.asarray(L.actuator_qpos_adr)[HEAD]
    table = np.zeros((len(NECK), len(PITCH), len(YAW), len(ROLL)))
    for i, n in enumerate(NECK):
        for j, p in enumerate(PITCH):
            for k, y in enumerate(YAW):
                for l, r in enumerate(ROLL):
                    q = home.copy()
                    q[adr] += [n, p, y, r]
                    table[i, j, k, l] = chk.gap(q)
    tmp = cache.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, table)
    os.replace(tmp, cache)
    return table


def head_gap(cmd_head: np.ndarray, task: str = "flat_terrain_backlash") -> np.ndarray:
    """Head-to-trunk distance for head command(s) [..., 4], interpolated on the grid (cells are about 3.5 degrees
    across; MARGIN covers what the interpolation can miss)."""
    T = head_gap_table(task)
    c = np.asarray(cmd_head, dtype=np.float64)
    idx, frac = [], []
    for a, ax in enumerate((NECK, PITCH, YAW, ROLL)):
        f = (np.clip(c[..., a], ax[0], ax[-1]) - ax[0]) / (ax[1] - ax[0])
        i = np.minimum(f.astype(int), len(ax) - 2)
        idx.append(i)
        frac.append(f - i)
    out = np.zeros(c.shape[:-1])
    for corner in range(16):
        d = [(corner >> b) & 1 for b in range(4)]
        w = np.ones(c.shape[:-1])
        for a in range(4):
            w = w * (frac[a] if d[a] else 1.0 - frac[a])
        out = out + w * T[idx[0] + d[0], idx[1] + d[1], idx[2] + d[2], idx[3] + d[3]]
    return out


def clamp_head(cmd_head: np.ndarray, task: str = "flat_terrain_backlash", margin: float = MARGIN) -> np.ndarray:
    """Head command(s) [..., 4] = neck pitch, head pitch, head yaw, head roll, pulled back to a pose the real head
    can reach. The sideways look (yaw) is kept; the tilt (roll) is given up first, then the two pitches are scaled
    towards level until the head has ``margin`` of air above the trunk."""
    want = np.array(cmd_head, dtype=np.float64, copy=True)
    flat = want.reshape(-1, 4)
    out = flat.copy()
    todo = head_gap(flat, task) < margin
    for s in np.linspace(1.0, 0.0, 21):
        for r in (1.0, 0.5, 0.0):
            if not todo.any():
                return out.reshape(want.shape)
            trial = flat[todo] * np.array([s, s, 1.0, r])
            ok = head_gap(trial, task) >= margin
            ids = np.flatnonzero(todo)[ok]
            out[ids] = trial[ok]
            todo[ids] = False
    out[todo] = flat[todo] * np.array([0.0, 0.0, 1.0, 0.0])  # level head: clear at every yaw
    return out.reshape(want.shape)
