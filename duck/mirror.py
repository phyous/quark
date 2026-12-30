"""The robot in a mirror: left and right exchanged, for the policy's observation and its actions.

The robot is symmetric, but nothing tells a policy so. Trained without a word about it, generation 16's first legs turned
right at any speed and stood still when asked to turn left gently (2026-12-21). With ``PPOConfig.mirror`` the learner pulls
what the policy does in a situation towards the mirror image of what it does in the mirrored situation.

    obs' = obs[..., perm] * sign,  action' = action[..., perm] * sign
"""

from __future__ import annotations

import numpy as np

# actuators: left leg (hip yaw, hip roll, hip pitch, knee, ankle), neck pitch, head pitch, head yaw, head roll, right leg
JOINT_PERM = np.r_[9:14, 5:9, 0:5]
JOINT_SIGN = np.array([-1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1], dtype=np.float32)


def action_mirror() -> tuple[np.ndarray, np.ndarray]:
    return JOINT_PERM.copy(), JOINT_SIGN.copy()


def obs_mirror(size: int) -> tuple[np.ndarray, np.ndarray]:
    """For the policy's observation (duck/env.py _get_obs): 101 numbers, or 107 with the sense of balance, and 33 more for every step of memory."""
    perm, sign = [], []

    def add(p, s):
        base = len(perm)
        perm.extend(base + int(i) for i in p)
        sign.extend(float(x) for x in s)

    add([0, 1, 2], [-1, 1, -1])  # gyro: a turning rate mirrors the other way round from a direction
    add([0, 1, 2], [1, -1, 1])  # accelerometer
    add(range(7), [1, -1, -1, 1, 1, -1, -1])  # command: ahead, sideways, turn, neck pitch, head pitch, head yaw, head roll
    for _ in range(6):  # joint angles, joint speeds, last three actions, motor targets
        add(JOINT_PERM, JOINT_SIGN)
    add([1, 0], [1, 1])  # contacts
    add([0, 1], [-1, -1])  # the beat: the other foot is half a stride later
    if size == 164 or (size >= 107 and (size - 107) % 33 == 0):
        add([0, 1, 2], [1, -1, 1])  # up
        add([0, 1, 2], [1, -1, 1])  # velocity
    if size == 164:  # 107 + 57: legs that are told how they were built (duck/env.py robot_card)
        add(range(3), [1, 1, -1])  # delay, the balance sensor's pitch and roll
        add([1, 0, 3, 2, 4, 5, 6], [1] * 7)  # dead switches; late, guessed, how soon
        add(JOINT_PERM, JOINT_SIGN)  # zeros
        add(JOINT_PERM, np.ones(14))  # stiffness
        add(JOINT_PERM, np.ones(14))  # strength
        add(range(5), [1, 1, 1, -1, 1])  # friction, grip, slope, mass
    while len(perm) < size and (size - len(perm)) % 33 == 0:  # the memory: gyro, joint angles, motor targets, contacts
        add([0, 1, 2], [-1, 1, -1])
        add(JOINT_PERM, JOINT_SIGN)
        add(JOINT_PERM, JOINT_SIGN)
        add([1, 0], [1, 1])
    if len(perm) != size:
        raise ValueError(f"no mirror for an observation of {size} numbers")
    return np.array(perm), np.array(sign, dtype=np.float32)
