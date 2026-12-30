# Copyright 2025 DeepMind Technologies Limited
# Copyright 2025 Antoine Pirrone - Steve Nguyen
#
# Upstream portions licensed under the Apache License, Version 2.0.
# See NOTICE.md and hardware/cad/upstream/LICENSE.
#
# Modified for Quark. Open Duck Playground's domain randomization now varies
# native MuJoCo models in a batch.

"""Builds the native MuJoCo training model for Open Duck Mini v2.

The upstream scene is reused as is, with two changes that do not affect the
physics:

* textures are dropped (the skybox alone is ~11.5 MB, and every environment
  gets its own randomized copy of the model);
* sensors are added for everything the environment reads that upstream takes
  from ``mjx.Data`` directly (actuator forces, foot/floor contact), so one
  batched ``mujoco.rollout`` call returns all of it.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import re
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "third_party" / "Open_Duck_Playground" / "playground" / "open_duck_mini_v2"

TASK_TO_SCENE = {
    "flat_terrain": "scene_flat_terrain.xml",
    "flat_terrain_backlash": "scene_flat_terrain_backlash.xml",
}

FEET_SITES = ["left_foot", "right_foot"]
FEET_GEOMS = ["left_foot_bottom_tpu", "right_foot_bottom_tpu"]
# Upstream constants.JOINTS_ORDER_NO_HEAD, used (as upstream does) to index
# the joint-position noise scales.
JOINTS_ORDER_NO_HEAD = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]


def _generated_scene_path(task: str) -> Path:
    return UPSTREAM / "xmls" / f"_duck_trainer_{task}.xml"


def build_scene_xml(task: str) -> Path:
    """Writes the training scene next to the upstream XMLs and returns its path."""
    if task not in TASK_TO_SCENE:
        raise ValueError(f"unsupported task {task!r}; choose from {sorted(TASK_TO_SCENE)}")
    src = UPSTREAM / "xmls" / TASK_TO_SCENE[task]
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; run scripts/fetch_upstream.sh first")

    # Names come from the unmodified upstream model.
    upstream_model = mujoco.MjModel.from_xml_path(str(src))
    actuators = [upstream_model.actuator(i).name for i in range(upstream_model.nu)]

    text = src.read_text()
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<asset>.*?</asset>", "", text, flags=re.DOTALL)
    text = text.replace(' material="groundplane"', "")

    sensors = ["  <sensor>"]
    for name in actuators:
        sensors.append(f'    <actuatorfrc name="dt_frc_{name}" actuator="{name}"/>')
    for site, geom in zip(FEET_SITES, FEET_GEOMS):
        sensors.append(
            f'    <contact name="dt_contact_{site}" geom1="{geom}" geom2="floor" num="1" data="found"/>'
        )
    sensors.append("  </sensor>")
    text = text.replace("</mujoco>", "\n".join(sensors) + "\n</mujoco>")

    out = _generated_scene_path(task)
    if not out.exists() or out.read_text() != text:  # several processes may load the model at once:
        tmp = out.with_suffix(f".{os.getpid()}.tmp")  # write only when needed, and atomically
        tmp.write_text(text)
        os.replace(tmp, out)
    return out


def load_model(task: str, sim_dt: float = 0.002) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(build_scene_xml(task)))
    model.opt.timestep = sim_dt
    return model


@dataclasses.dataclass
class Layout:
    """Index bookkeeping shared by the environment and the randomizer."""

    nq: int
    nv: int
    nu: int
    nstate: int  # size of mjSTATE_FULLPHYSICS
    actuator_names: list[str]
    actuator_qpos_adr: np.ndarray  # (nu,)
    actuator_dof_adr: np.ndarray  # (nu,)
    backlash_qpos_adr: np.ndarray  # (nu,), -1 where the joint has no backlash joint
    home_qpos: np.ndarray
    home_ctrl: np.ndarray
    sensor_slices: dict[str, slice]
    frc_slice: slice
    contact_adr: np.ndarray  # (2,), left then right
    friction_dofs: np.ndarray  # dofs that have frictionloss (the actuated ones)
    friction_qpos_adr: np.ndarray
    qpos_noise_scale: np.ndarray


def make_layout(model: mujoco.MjModel, noise_scales: dict[str, float] | None = None) -> Layout:
    noise_scales = noise_scales or {"hip_pos": 0.03, "knee_pos": 0.05, "ankle_pos": 0.08}
    nu = model.nu
    actuator_names = [model.actuator(i).name for i in range(nu)]
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    act_jnt = [model.joint(n).id for n in actuator_names]
    actuator_qpos_adr = np.array([model.jnt_qposadr[j] for j in act_jnt])
    actuator_dof_adr = np.array([model.jnt_dofadr[j] for j in act_jnt])
    backlash_qpos_adr = np.array(
        [
            model.jnt_qposadr[model.joint(n + "_backlash").id] if n + "_backlash" in joint_names else -1
            for n in actuator_names
        ]
    )

    sensor_slices = {}
    for i in range(model.nsensor):
        adr, dim = int(model.sensor_adr[i]), int(model.sensor_dim[i])
        sensor_slices[model.sensor(i).name] = slice(adr, adr + dim)
    frc_adrs = [sensor_slices[f"dt_frc_{n}"].start for n in actuator_names]
    assert frc_adrs == list(range(frc_adrs[0], frc_adrs[0] + nu)), "actuatorfrc sensors must be contiguous"
    contact_adr = np.array([sensor_slices[f"dt_contact_{s}"].start for s in FEET_SITES])

    friction_dofs = np.array([i for i in range(model.nv) if model.dof_frictionloss[i] > 0])
    friction_qpos_adr = model.jnt_qposadr[model.dof_jntid[friction_dofs]]

    # Upstream quirk, kept on purpose: the hip/knee/ankle indices are looked up
    # in the 10-joint leg list but applied to the 14-actuator vector, so some
    # head joints get noise and the right leg (except hip yaw) gets none.
    qpos_noise_scale = np.zeros(nu)
    for idx, name in enumerate(JOINTS_ORDER_NO_HEAD):
        if "_hip" in name:
            qpos_noise_scale[idx] = noise_scales["hip_pos"]
        elif "_knee" in name:
            qpos_noise_scale[idx] = noise_scales["knee_pos"]
        elif "_ankle" in name:
            qpos_noise_scale[idx] = noise_scales["ankle_pos"]

    key = model.key("home")
    return Layout(
        nq=model.nq,
        nv=model.nv,
        nu=nu,
        nstate=mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS),
        actuator_names=actuator_names,
        actuator_qpos_adr=actuator_qpos_adr,
        actuator_dof_adr=actuator_dof_adr,
        backlash_qpos_adr=backlash_qpos_adr,
        home_qpos=np.array(key.qpos),
        home_ctrl=np.array(key.ctrl),
        sensor_slices=sensor_slices,
        frc_slice=slice(frc_adrs[0], frc_adrs[0] + nu),
        contact_adr=contact_adr,
        friction_dofs=friction_dofs,
        friction_qpos_adr=friction_qpos_adr,
        qpos_noise_scale=qpos_noise_scale,
    )


TORSO_BODY_ID = 1  # upstream randomize.py constant (this is the massless "base" body)


def randomized_models(
    model: mujoco.MjModel, n: int, rng: np.random.Generator, enable: bool = True
) -> list[mujoco.MjModel]:
    """One model per environment, randomized like upstream ``domain_randomize``.

    Same fields, same ranges, same indices as upstream, including two upstream
    quirks: the torso mass offset and centre-of-mass jitter land on body 1
    (the massless ``base`` body, so it ends up with a mass in [-0.1, 0.1] kg),
    and the "floor friction" draw targets geom 0, a non-colliding visual geom,
    so it has no effect and is skipped here.
    """
    layout = make_layout(model)
    dofs = layout.friction_dofs
    qadr = layout.friction_qpos_adr
    nu = model.nu
    out = []
    for _ in range(n):
        m = copy.copy(model)
        if enable:
            m.dof_frictionloss[dofs] = model.dof_frictionloss[dofs] * rng.uniform(0.9, 1.1, nu)
            m.dof_armature[dofs] = model.dof_armature[dofs] * rng.uniform(1.0, 1.05, nu)
            m.body_ipos[TORSO_BODY_ID] = model.body_ipos[TORSO_BODY_ID] + rng.uniform(-0.05, 0.05, 3)
            m.body_mass[:] = model.body_mass * rng.uniform(0.9, 1.1, model.nbody)
            m.body_mass[TORSO_BODY_ID] += rng.uniform(-0.1, 0.1)
            m.qpos0[qadr] = model.qpos0[qadr] + rng.uniform(-0.03, 0.03, nu)
            factor = rng.uniform(0.9, 1.1, nu)
            kp = model.actuator_gainprm[:, 0]
            m.actuator_gainprm[:, 0] = kp * factor
            m.actuator_biasprm[:, 1] = -kp * factor
        out.append(m)
    return out
