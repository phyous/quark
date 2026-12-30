"""The robot's shape in numbers (data/body.npz, made by export.py): where its feet and its camera are for given joint angles, and where the head may go."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("QUARK_DATA") or Path(__file__).resolve().parent / "data")  # (QUARK_DATA: to try legs that are still in training)


class Shape:
    def __init__(self, path=DATA / "body.npz"):
        z = np.load(path, allow_pickle=False)
        self.d = {k: z[k] for k in z.files}
        self.names = [str(n) for n in self.d["names"]]
        self.home = self.d["home"].astype(np.float64)
        self.legs = [self._limb("left"), self._limb("right")]
        self.head = self._limb("head")
        self.gap = self.d["gap"].astype(np.float64)
        self.gap_axes = [self.d[f"gap_{k}"] for k in ("neck", "pitch", "yaw", "roll")]

    def __getitem__(self, k):
        return self.d[k]

    def _limb(self, name):
        d = self.d
        return dict(pos=d[f"{name}_pos"], rot=d[f"{name}_rot"], servo=d[f"{name}_servo"], end=d[f"{name}_end"], end_rot=d[f"{name}_end_rot"])

    @staticmethod
    def reach(limb, angle, speed=None):
        """Where the end of a limb is in the trunk's frame, how it is turned, and (with joint speeds) how fast it moves there: p (3), R (3, 3), v (3)."""
        p, R = np.zeros(3), np.eye(3)
        axes, at, w = [], [], []
        for pos, rot, k in zip(limb["pos"], limb["rot"], limb["servo"]):
            p = p + R @ pos
            R = R @ rot
            if k >= 0:
                a = angle[k]
                c, s = np.cos(a), np.sin(a)
                axes.append(R[:, 2])
                at.append(p)
                w.append(0.0 if speed is None else speed[k])
                R = np.column_stack((c * R[:, 0] + s * R[:, 1], c * R[:, 1] - s * R[:, 0], R[:, 2]))
        end = p + R @ limb["end"]
        if speed is None:
            return end, R @ limb["end_rot"], None
        a, d = np.array(axes) * np.array(w)[:, None], end - np.array(at)
        v = np.array([(a[:, 1] * d[:, 2] - a[:, 2] * d[:, 1]).sum(), (a[:, 2] * d[:, 0] - a[:, 0] * d[:, 2]).sum(), (a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]).sum()])
        return end, R @ limb["end_rot"], v

    def weight(self, angle, up) -> np.ndarray:
        """What each servo has to give to hold what it carries, N m in its joint's own direction (14). ``up``: that way, in the trunk's axes."""
        d = self.d
        n = len(d["body_kg"])
        P, R, C, mine, out = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3)), [], np.zeros(14)
        for b in range(n):
            o, k = int(d["body_parent"][b]), int(d["body_servo"][b])
            p0, R0 = (P[o], R[o]) if o >= 0 else (np.zeros(3), np.eye(3))
            P[b], R[b] = p0 + R0 @ d["body_pos"][b], R0 @ d["body_rot"][b]
            if k >= 0:
                c, s = np.cos(angle[k]), np.sin(angle[k])
                R[b] = R[b] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            C[b] = P[b] + R[b] @ d["body_com"][b]
            mine.append({b} | (mine[o] if o >= 0 else set()))  # itself, and all that it hangs on
        for b in range(n):
            if (k := int(d["body_servo"][b])) >= 0:
                out[k] = sum(9.81 * d["body_kg"][i] * np.cross(C[i] - P[b], up) @ R[b][:, 2] for i in range(n) if b in mine[i])
        return out

    # ---- the head and the trunk (metal-mjx duck/clearance.py, held against it in tests/test_same.py)

    def head_gap(self, head: np.ndarray) -> np.ndarray:
        """Air between head and trunk, m, for head commands [..., 4] (neck pitch, head pitch, yaw, roll)."""
        c, T = np.asarray(head, dtype=np.float64), self.gap
        idx, frac = [], []
        for a, ax in enumerate(self.gap_axes):
            f = (np.clip(c[..., a], ax[0], ax[-1]) - ax[0]) / (ax[1] - ax[0])
            i = np.minimum(f.astype(int), len(ax) - 2)
            idx.append(i)
            frac.append(f - i)
        out = np.zeros(c.shape[:-1])
        for corner in range(16):
            d = [corner >> b & 1 for b in range(4)]
            w = np.ones(c.shape[:-1])
            for a in range(4):
                w = w * (frac[a] if d[a] else 1.0 - frac[a])
            out = out + w * T[idx[0] + d[0], idx[1] + d[1], idx[2] + d[2], idx[3] + d[3]]
        return out

    _TRY = np.array([[s, s, 1.0, r] for s in np.linspace(1.0, 0.0, 21) for r in (1.0, 0.5, 0.0)] + [[0.0, 0.0, 1.0, 0.0]])

    def clear_head(self, head: np.ndarray) -> np.ndarray:
        """A head command pulled back to a pose with air between head and trunk: the tilt is given up first, then both pitches, never the look sideways."""
        head = np.asarray(head, dtype=np.float64)
        margin = float(self.d["gap_margin"])
        if self.head_gap(head) >= margin:
            return head.copy()
        tries = head * self._TRY
        ok = self.head_gap(tries) >= margin
        ok[-1] = True
        return tries[int(np.argmax(ok))]
