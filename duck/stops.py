"""Where the legs' joints really stop: the printed parts and servos meeting, measured on the full CAD (2026-12-21/22, 0.6 mm voxels).

Upstream's joint ranges are the model's, not the robot's. Most let a joint go on after the parts have met. The knee's does the
opposite: it ends at 90 degrees, where the real one has 6 mm of air left and goes on to about 108 (the corners of the shin's
sheets then meet the thigh's spacer: two patches of a few square millimetres, nothing to rest on). Every walking policy up to
generation 15 and most of the runs after it stood with a knee leaning on that limit, its weight carried by a stop that does not
exist. On the robot the knee servo has to hold it. So: the legs' real ranges here, the knee's a little short of contact.
"""

from __future__ import annotations

import mujoco
import numpy as np

# degrees, the left leg's signs; the right hip's joints are mirrored
STOPS = {"hip_yaw": (-26, 26), "hip_roll": (-25, 25), "hip_pitch": (-70, 15), "knee": (-30, 106), "ankle": (-68, 56)}


def leg_stops(joint: str) -> tuple[float, float] | None:
    """The real range of a leg joint of the model (left_hip_pitch, ...), rad; None for any other joint."""
    side, _, key = joint.partition("_")
    if side not in ("left", "right") or key not in STOPS:
        return None
    lo, hi = STOPS[key]
    if side == "right" and key.startswith("hip"):
        lo, hi = -hi, -lo
    return float(np.radians(lo)), float(np.radians(hi))


def apply_stops(m: mujoco.MjModel, rng: np.random.Generator | None = None, vary: float = 2.0) -> None:
    """Give a compiled model the real ranges (with ``rng``: each end moved by up to ``vary`` degrees; the CAD is good to 1.5 mm)."""
    for j in range(m.njnt):
        s = leg_stops(m.joint(j).name)
        if s is not None:
            m.jnt_range[j] = np.array(s) + (np.radians(rng.uniform(-vary, vary, 2)) if rng is not None else 0.0)
