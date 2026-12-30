"""The physical robot and the ground it stands on, as the simulator should assume them.

The walking policy was trained on a CAD model on a perfect floor. The robot that gets built is not
that: it carries a bigger computer, microphones and a bigger battery, its servos may be weaker than
the model's, and a park is not a lab floor. This file is the one place where those assumptions are
written down, so that the examination Quark sits is of the robot we intend to build, on the ground
we intend to put it on. When there is a real robot, measured values replace the estimates here
(weigh the parts, read the servos' own load and current reports) and the same file drives training.

Estimates are marked as such. Sources for the servo figures: the Feetech STS3215 7.4 V datasheet
(stall torque 19.5 kg cm = 1.91 N m, rated load 5 kg cm = 0.49 N m, no-load speed 52 rpm, stall
current 2.5 A). The CAD-derived model lets a servo reach 3.23 N m.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
from duck.rugged import floor_geoms, lump_geoms, lumpy_model

MODEL_TORQUE_NM = 3.23
DATASHEET_STALL_NM = 1.91


@dataclasses.dataclass(frozen=True)
class Build:
    """What is bolted to the robot beyond the CAD model, and how strong its servos are."""

    name: str
    about: str
    head_kg: float = 0.0  # added to the head (estimate)
    trunk_kg: float = 0.0  # added to the trunk (estimate)
    torque_nm: float = MODEL_TORQUE_NM  # the most a servo can make
    mass_scale: float = 1.0  # every part, e.g. for a different print density
    parts: bool = False  # every body's mass, centre of mass and inertia come from the parts list (hardware/parts.json)
    inertials: str = ""  # which build of hardware/inertials.json ("": its top-level bodies, the two-cell companion)
    power: str = ""  # quark/parts.py profile of the servo and battery ("": 7.4 V on two cells)
    servo: dict | None = None  # the position servo as the physics has it: kp, damping, frictionloss, armature (None: the model's)
    # (servo may also carry ``back_emf``, N m s/rad: the motor's own braking, which counts inside its torque limit; and ``load``: how the
    # friction in its gears grows with what goes through them, BAM's model M4: quark/body.py works that out at every control step; ``ramp``, rad/s:
    # how fast the servo's own aim follows its orders)
    max_speed: float | None = None  # rad/s the servo's firmware moves its target at most (None: the model's 5.24)
    fixed: tuple[str, ...] = ()  # joints this robot does not have: held at home by a printed bracket, no motor there


@dataclasses.dataclass(frozen=True)
class Ground:
    name: str
    about: str
    grip: float = 0.6  # friction coefficient of the sole on it
    soft: float = 0.02  # contact time constant, s (0.02: hard floor; turf and carpet are slower)
    lumps_m: float = 0.0  # tallest lump, m (rounded lumps 4 to 9 cm across)
    lump_cover: float = 0.0  # share of the ground under a lump
    slope_deg: float = 0.0


BUILDS = {
    "cad": Build("cad", "the stock robot exactly as its CAD model describes it"),
    "companion": Build(
        "companion",
        "the robot we intend to build: about 100 g more in the head (camera, microphone array, speaker) and 250 g more in the "
        "trunk (a larger computer with cooling, a larger battery), with servos held to their datasheet stall torque",
        head_kg=0.10, trunk_kg=0.25, torque_nm=DATASHEET_STALL_NM),
    # From the fit check on the upstream CAD: a Compute Module 5 and a
    # two-microphone board in the trunk, nothing added to the head; shells printed with two to three walls.
    "fitted": Build(
        "fitted",
        "the fitted design: about 40 g more in the head (shell walls) and 200 g more in the trunk (computer, "
        "microphone board, regulator, wiring), servos held to their datasheet stall torque",
        head_kg=0.04, trunk_kg=0.20, torque_nm=DATASHEET_STALL_NM),
    # The robot of the parts list: 162 entries (printed parts by wall and infill, 14 servos, electronics, cells, wiring,
    # fasteners), each on the body it is bolted to, summed into that body's mass, centre of mass and inertia.
    "parts": Build(
        "parts",
        "the original parts model: every body carries the mass, centre of mass and inertia of the parts bolted to it "
        "(2.37 kg in all), with servos held to their datasheet stall torque",
        torque_nm=DATASHEET_STALL_NM, parts=True),
    # The same robot with servos as strong as real units were measured to be (Rhoban's identification of the 7.4 V
    # STS3215: 3.4 to 3.8 N m at stall, 1.18 N m/A), which is the model upstream's real ducks walk on. The datasheet
    # says 1.91 N m and 0.785 N m/A. Until one servo is on a bench both are
    # carried: "parts" is the worst case, this the expected one.
    "parts_measured": Build(
        "parts_measured",
        "the original parts model with servos as strong as real units were measured to be (3.35 N m in the model)",
        torque_nm=MODEL_TORQUE_NM, parts=True),
    # The initial 12 V design: the 12 V STS3215 in all fourteen joints on three cells, cliff sensors
    # and dock contacts, 2.46 kg. Stall torque as read on a scale (3.24 N m at 2.8 A); the position loop at firmware
    # gain 16, which keeps the stiffness the legs were trained with (BAM's export at 12 V and gain 32 gives 39.3 N m/rad);
    # damping so that the torque-speed line reaches zero at the measured top speed (3.24 N m / 4.92 rad/s: the
    # identified motor is stronger at speed than this line, so this is the careful reading); constant friction and rotor
    # inertia from BAM's identification of this servo. The friction that grows with load is not in the physics yet.
    "home_12v": Build(
        "home_12v",
        "the picked build: 12 V STS3215 servos on three cells, cliff sensors and dock contacts (2.46 kg), stall torque as "
        "measured on a scale (3.24 N m)",
        torque_nm=3.24, parts=True, inertials="home-12v", power="12v",
        servo=dict(kp=19.65, damping=0.66, frictionloss=0.137, armature=0.0251), max_speed=4.92),
}
# Proposed 2026-12-22: the same skeleton, legs and servos with about forty things fewer in it. One Raspberry
# Pi 5 (2 GB) on the chest plate for the module, its carrier, the hub and the Pi Zero; a welded pack on the back plate; microphones and speaker
# together in the head; the antennas two bare lines; no lamp, foot switches (the feet's touch is worked out from the leg motors' own reports: robot/feet.py), rear
# cliff sensor or dock contacts. home_12v stays what it was, so that the two can be measured side by side.
_12V = {k: getattr(BUILDS["home_12v"], k) for k in ("torque_nm", "parts", "power", "servo", "max_speed")}
BUILDS["slim"] = Build("slim", "the slim robot: one computer, a welded pack, no foot switches, lamp or antenna motors (2.39 kg); servos as in home_12v", inertials="slim", **_12V)
BUILDS["slim_noroll"] = Build("slim_noroll", "the slim robot without the head's tilt: a printed bracket in place of that motor (2.33 kg)", inertials="slim-noroll",
                              fixed=("head_roll",), **_12V)

# The same robot with the servo as it was measured (2026-12-22; hardware/behaviour.json model.mujoco, Rhoban's identification of the 12 V
# STS3215): at the servo's own firmware gain of 32, 39.3 N m/rad; the motor brakes itself with kt^2/R = 1.33 N m s/rad, inside its torque limit;
# friction 0.137 N m, and 0.091 more for each N m that goes through the gears, and a little more near standstill. home_12v has half that gain and
# half that damping, but the damping does not halve with the gain. The critic of generation 19's body found it (work/critique19/body.md).
_MEASURED = dict(kp=39.31, damping=0.0474, back_emf=2.249**2 / 3.79, frictionloss=0.137, armature=0.0251,
                 ramp=3400 * 2 * np.pi / 4096,  # rad/s: how fast its aim moves to where it is told (register 46, goal speed); it does not jump there
                 load=dict(base=0.1368, share=0.0910, stribeck=0.0758, speed=1.0, power=1.887))
BUILDS["home_12v_g32"] = dataclasses.replace(BUILDS["home_12v"], name="home_12v_g32", servo=_MEASURED,
                                             about="the picked build with the 12 V servo as it was measured, at the servo's own gain of 32")
# only to see what the mistake of one morning costs: the guide told its builder to set 16 (2026-12-22, until noon)
BUILDS["home_12v_g16"] = dataclasses.replace(BUILDS["home_12v_g32"], name="home_12v_g16", servo=dict(_MEASURED, kp=39.31 / 2), about="the same with the servo's gain set to 16")
# Generation 21: a second pack in the trunk, 173 g with its seat and wires, for an evening that is four hours long instead of two. It costs the walk nothing (work/gen21/legs.md, section 9)
BUILDS["slim2p"] = Build("slim2p", "the slim robot with a second pack in the trunk (2.56 kg); servos as in home_12v", inertials="slim-2pack", **{**_12V, "power": "12v-2pack"})
for _n in ("slim", "slim_noroll", "slim2p"):  # and the slim robots with the servo as measured
    BUILDS[f"{_n}_g32"] = dataclasses.replace(BUILDS[_n], name=f"{_n}_g32", servo=_MEASURED, about=BUILDS[_n].about + "; the servo as measured, at the factory's gain of 32")

GROUNDS = {
    "lab": Ground("lab", "the flat, hard floor the policy was first trained on"),
    "indoor": Ground("indoor", "polished indoor floor", grip=0.35),
    "path": Ground("path", "gravel path: hard, small stones on a quarter of it", grip=0.6, lumps_m=0.006, lump_cover=0.25),
    "soft": Ground("soft", "test ground: level and smooth but soft like turf", grip=0.6, soft=0.05),
    "grippy": Ground("grippy", "test ground: level, smooth and hard with a grippy surface", grip=0.8),
    "slope3": Ground("slope3", "test ground: hard floor on a 3 degree slope", slope_deg=3.0),
    "slope6": Ground("slope6", "test ground: hard floor on a 6 degree slope", slope_deg=6.0),
    "lawn": Ground("lawn", "park lawn: soft, grippy, with a centimetre-high lump on 8% of it", grip=0.8, soft=0.05, lumps_m=0.010,
                   lump_cover=0.08),
}

FIELD_HALF = 2.0  # lumps are laid out within this distance of the origin and repeat beyond it


def base_model(task: str, sim_dt: float, ground: Ground, seed: int = 0) -> mujoco.MjModel | None:
    """A compiled scene with lumps if the ground has any (None: the stock flat scene will do)."""
    if ground.lumps_m <= 0:
        return None
    return lumpy_model(task, sim_dt, height=ground.lumps_m, seed=seed, half=FIELD_HALF, cover=ground.lump_cover)


def apply(m: mujoco.MjModel, build: Build, ground: Ground, base: mujoco.MjModel | None = None) -> None:
    """Write a build and a ground into a model (the one the physics steps with). ``base`` is the model before this
    robot's own random variation was drawn, so that the variation can be kept on top of the parts list."""
    if build.parts:
        apply_parts(m, base=base, build=build.inertials)
    if build.servo:  # this robot's own variation of each (gain, friction, rotor inertia) stays on top, as a ratio
        acts = np.arange(m.nu)
        dofs = m.jnt_dofadr[m.actuator_trnid[acts, 0]]
        ref = base if base is not None else m
        gain = m.actuator_gainprm[acts, 0] / ref.actuator_gainprm[acts, 0] * build.servo["kp"]
        m.actuator_gainprm[acts, 0], m.actuator_biasprm[acts, 1] = gain, -gain
        m.dof_damping[dofs] = build.servo["damping"]
        if build.servo.get("back_emf"):
            m.actuator_biasprm[acts, 2] = -build.servo["back_emf"]
        m.dof_frictionloss[dofs] = m.dof_frictionloss[dofs] / np.maximum(ref.dof_frictionloss[dofs], 1e-9) * build.servo["frictionloss"]
        m.dof_armature[dofs] = m.dof_armature[dofs] / np.maximum(ref.dof_armature[dofs], 1e-9) * build.servo["armature"]
    fl = floor_geoms(m)
    m.geom_friction[fl, 0] = ground.grip
    m.geom_solref[fl, 0] = ground.soft
    a = np.radians(ground.slope_deg)
    m.opt.gravity[:] = [9.81 * np.sin(a), 0.0, -9.81 * np.cos(a)]
    m.body_mass[:] *= build.mass_scale
    m.body_inertia[:] *= build.mass_scale
    for body, kg in (("head_assembly", build.head_kg), ("trunk_assembly", build.trunk_kg)):
        if kg:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
            s = (m.body_mass[b] + kg) / m.body_mass[b]
            m.body_mass[b] *= s
            m.body_inertia[b] *= s
    m.actuator_forcerange[:] *= build.torque_nm / MODEL_TORQUE_NM
    for name in build.fixed:  # a joint that is not there: held within a tenth of a degree of home, by nothing that draws current
        j = m.joint(name).id
        home = m.key_qpos[0][m.jnt_qposadr[j]] if m.nkey else 0.0
        m.jnt_range[j], m.jnt_limited[j] = [home - 0.002, home + 0.002], 1
        back = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_backlash")
        if back >= 0:
            m.jnt_range[back] = [-1e-4, 1e-4]
        for a in np.flatnonzero(m.actuator_trnid[:, 0] == j):
            m.actuator_gainprm[a, 0] = m.actuator_biasprm[a, 1] = m.actuator_biasprm[a, 2] = 0.0


INERTIALS = Path(__file__).resolve().parent.parent / "hardware" / "inertials.json"


def apply_parts(m: mujoco.MjModel, path: Path = INERTIALS, base: mujoco.MjModel | None = None, build: str = "") -> dict:
    """Give every body of the model the mass, centre of mass and inertia of the parts that are bolted to it
    (hardware/parts.json, turned into per-body inertials by hardware/inertials.py). Returns {body: mass change, kg}.

    MuJoCo keeps a body's inertia as three principal moments plus the orientation of the principal axes, so the
    tensor from the parts is diagonalised here."""
    data = json.loads(Path(path).read_text())
    changed = {}
    for name, b in (data["builds"][build] if build else data["bodies"]).items():
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            continue
        changed[name] = float(b["mass_kg"]) - float(m.body_mass[i])
        # this robot's own variation (upstream's randomization of mass and of the trunk's centre of mass) stays on top
        vary = float(m.body_mass[i] / base.body_mass[i]) if base is not None and base.body_mass[i] > 0 else 1.0
        shift = (m.body_ipos[i] - base.body_ipos[i]) if base is not None else 0.0
        m.body_mass[i] = b["mass_kg"] * vary
        m.body_ipos[i] = np.asarray(b["com_m"]) + shift
        w, v = np.linalg.eigh(np.asarray(b["inertia_kgm2"], dtype=np.float64))
        if np.linalg.det(v) < 0:
            v[:, 2] *= -1  # a rotation, not a reflection
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(v).ravel())
        m.body_inertia[i] = np.maximum(w, 1e-9) * vary
        m.body_iquat[i] = q
    return changed


class LumpField:
    """Keeps the patch of lumps under the robot. Each lump shows up at its nearest copy on a grid
    of period 2 * FIELD_HALF, so the ground goes on for ever and only lumps far from the robot
    move. The patch has a clear spot in its middle (duck.rugged.START_CLEAR); ``set_down`` puts
    that spot under the robot, because a robot placed with a foot inside a lump is thrown into the
    air, which is the simulator's doing and not the ground's."""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.ids = lump_geoms(m)
        self.base = m.geom_pos[self.ids, :2].copy() if len(self.ids) else None
        self.origin = np.zeros(2)
        if self.base is not None:
            # MuJoCo indexes a body's shapes by where they were when the model was compiled, and a lump that has
            # moved is not found by that index (the foot passes through it). Without the index every lump is checked.
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE

    def set_down(self, x: float, y: float) -> None:
        self.origin = np.array([x, y], dtype=np.float64)
        self.follow(x, y)

    def follow(self, x: float, y: float) -> None:
        if self.base is None:
            return
        period = 2 * FIELD_HALF
        rel = np.array([x, y]) - self.origin
        self.m.geom_pos[self.ids, :2] = self.origin + self.base + period * np.round((rel - self.base) / period)
