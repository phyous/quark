# Copyright 2023 DeepMind Technologies Limited
#
# Upstream portions licensed under the Apache License, Version 2.0.
# See NOTICE.md and hardware/cad/upstream/LICENSE.
#
# Modified for Quark. MuJoCo MJX convex mesh processing now prepares
# constants for the Metal and C++ physics kernels.

"""Exports a MuJoCo model into the constants and generated code the physics
core needs, and rejects models that use features the core does not implement.

Supported: kinematic trees of free and hinge joints; position-style actuators
on joints (fixed gain, affine bias, optional ctrl and force ranges); joint
limits; dof friction loss, damping and armature; plane vs convex-mesh
and convex-mesh vs convex-mesh contacts with condim 3 and pyramidal cones;
Newton solver with one iteration (MJX's fast path); Euler integration with
implicit damping disabled; site IMU/frame sensors, actuator-force sensors and
contact-found sensors.

Collision pairs the core cannot handle (anything else, e.g. primitives) are
reported in ``ModelSpec.skipped_pairs`` and are not simulated.

Per-environment parameters (``pack_params``): everything a training world varies
per robot. The step reads them from one row of a device buffer: body masses,
centres of mass and inertia tensors, friction loss, armature, damping, ``qpos0``,
actuator gain, bias terms and force range, joint ranges, gravity, and for each
foot-floor pair the friction coefficient and the contact stiffness and damping
(from the mixed ``solref``).
"""

from __future__ import annotations

import collections
import dataclasses
from pathlib import Path

import mujoco
import numpy as np

from . import gen, gen_solve
from . import terrain as TR

CORE = Path(__file__).with_name("core.h")


class Unsupported(ValueError):
    pass


@dataclasses.dataclass
class ServoParams:
    """The servo in the loop (``export(..., servo=True)``): what the step computes inside the kernel, per
    environment and per physics step, on top of the position actuator.

    * Gearbox friction that grows with the load (Rhoban's BAM friction model, github.com/Rhoban/bam):
      friction loss = the joint's own + ``load_friction`` x |external torque - motor torque|, both taken from
      the previous physics step, plus the optional Stribeck term
      exp(-|speed / dtheta_stribeck|^alpha) x (friction_stribeck + load_friction_stribeck x the same load).
      The defaults are BAM's M4 fit of the Feetech STS3215 at 7.4 V (Stribeck off: it is 0.011 N m).
    * A battery bus shared by all servos: volts = open-circuit volts(state of charge) - r_int x current, with
      the current from every servo's winding heat and mechanical work; gain and torque limit of every servo
      follow volts / rated_v the next step.
    * A temperature per servo: dT/dt = (i^2 R - (T - ambient) / r_th) / c_th, with the winding resistance
      rising ``COPPER_PER_K`` per kelvin (so a hot servo is weaker and makes more heat for the same torque).

    The electrical and thermal equations and their defaults are those of quark-duck's ``quark/parts.py``
    (PowerAndHeat), advanced every physics step instead of every control step.
    """

    load_friction: float = 0.20787198380836144  # BAM M4 load_friction_base, N m of friction per N m through the gearbox
    friction_stribeck: float = 0.0  # BAM M4: 0.011100113067732035
    load_friction_stribeck: float = 0.0  # BAM M4: 4.889373048017924e-05
    dtheta_stribeck: float = 0.4432191636630576
    alpha: float = 9.985595141530244
    kt: float = 0.765  # N m per A at the output (datasheet; as identified on real units: 1.1776)
    r_ohm: float = 2.96  # winding resistance at 25 C (identified: 2.4787)
    r_int: float = 0.28  # ohm from the cells to the servo rail
    r_th: float = 13.6  # K per W to still air
    c_th: float = 27.7  # J per K
    ambient: float = 25.0  # C
    electronics_w: float = 8.7  # what the rest of the robot draws from the pack
    rated_v: float = 7.4  # the voltage at which the model's gain and force range hold
    wh: float = 21.6  # the pack's capacity

    FIELDS = ("load_friction", "friction_stribeck", "load_friction_stribeck", "dtheta_stribeck", "alpha", "kt", "r_ohm", "r_int",
              "r_th", "c_th", "ambient", "electronics_w", "rated_v", "wh")

    def array(self) -> np.ndarray:
        return np.array([getattr(self, f) for f in self.FIELDS], dtype=np.float64)


COPPER_PER_K = 0.00393  # a copper winding's resistance rises 0.39% per kelvin
# open-circuit volts of the pack against state of charge, 0 to 1 in equal steps: the Molicel P30B's datasheet
# discharge curve at 0.6 A, two cells in series (quark-duck quark/parts.py BatterySpec.ocv)
OCV_TABLE = tuple(2 * v for v in (2.5, 2.91, 3.08, 3.27, 3.46, 3.56, 3.68, 3.77, 3.86, 3.97, 4.06, 4.08, 4.2))


def servo_state_size(nu: int) -> int:
    """Per-environment servo state: volts, state of charge at the start, joules drawn since, winding heat since
    it was last cleared (J), then each servo's temperature (C) and gearbox load (N m)."""
    return 4 + 2 * nu


def servo_initial_state(nu: int, soc: float = 1.0, temp: float | np.ndarray = 25.0) -> np.ndarray:
    out = np.zeros(servo_state_size(nu))
    out[0] = np.interp(soc, np.linspace(0.0, 1.0, len(OCV_TABLE)), OCV_TABLE)
    out[1] = soc
    out[4 : 4 + nu] = temp
    return out


@dataclasses.dataclass
class ModelSpec:
    sizes: dict[str, int]
    scalars: dict[str, float]
    int_arrays: dict[str, np.ndarray]
    real_arrays: dict[str, np.ndarray]
    sensor_code: str
    skipped_pairs: list[tuple[str, str]]
    nparam: int  # size of a full per-environment parameter row (param_values)
    # default per-environment parameters, in the packed layout
    default_params: np.ndarray
    param_slices: dict[str, slice]
    live: object = None  # gen.Live: which parameters the generated step reads per environment, and how

    @property
    def nlive(self) -> int:
        """Size of an environment's row in the generated step's parameter buffer."""
        return self.live.n

    def live_rows(self, params: np.ndarray) -> np.ndarray:
        """Full parameter rows (param_values) as the rows the generated step reads."""
        return self.live.rows(params)

    convex_meshes: list = dataclasses.field(default_factory=list)
    step_parts: dict = None
    axes: object = None
    pair_geoms: list = dataclasses.field(default_factory=list)  # (plane geom, mesh geom) of each simulated plane pair
    lim_jnt: np.ndarray = None  # joints with limits, in row order
    timestep: float = 0.0
    impratio: float = 1.0
    servo: bool = False  # the servo model runs inside the step (ServoParams)
    terrain: object = None  # Terrain: what lies on the floor, if anything

    @property
    def nservo(self) -> int:
        return servo_state_size(self.sizes["NU"])

    @property
    def nq(self) -> int:
        return self.sizes["NQ"]

    @property
    def nv(self) -> int:
        return self.sizes["NV"]

    @property
    def nu(self) -> int:
        return self.sizes["NU"]

    @property
    def nsens(self) -> int:
        return self.sizes["NSENS"]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise Unsupported(msg)


def _hull_vertices(m: mujoco.MjModel, mesh_id: int) -> np.ndarray:
    """Convex-hull vertices of a mesh, in MJX's order (``mjx/_src/mesh.py``)."""
    beg = m.mesh_vertadr[mesh_id]
    end = beg + m.mesh_vertnum[mesh_id]
    vert = m.mesh_vert[beg:end]
    graph = m.mesh_graph[m.mesh_graphadr[mesh_id] :]
    numvert = graph[0]
    vert_globalid = graph[2 + numvert : 2 + 2 * numvert]
    return np.array(vert[vert_globalid], dtype=np.float64)


_MAX_HULL_FACE_VERTICES = 20


def _convex_mesh(m: mujoco.MjModel, mesh_id: int) -> dict[str, np.ndarray]:
    """Faces, face normals and edges of a mesh's convex hull.

    This is MJX's ``mesh.convex`` (Apache-2.0, Copyright DeepMind Technologies
    Limited): hull triangles from MuJoCo's mesh graph, coplanar triangles
    merged into polygons (padded to a common vertex count by repeating the
    last vertex), and for every hull edge the normals of its two faces. The
    same libraries are used so the vertex, face and edge order match MJX's.
    """
    import trimesh
    from scipy import spatial

    beg = m.mesh_vertadr[mesh_id]
    vert = m.mesh_vert[beg : beg + m.mesh_vertnum[mesh_id]]
    graph = m.mesh_graph[m.mesh_graphadr[mesh_id] :]
    numvert, numface = int(graph[0]), int(graph[1])
    vert_globalid = graph[2 + numvert : 2 + 2 * numvert]
    off = 2 + 2 * numvert + numvert + 3 * numface
    face_globalid = graph[off : off + 3 * numface].reshape((-1, 3))
    vert = vert[vert_globalid]
    vertex_map = dict(zip(vert_globalid, np.arange(vert_globalid.shape[0])))
    face = np.vectorize(vertex_map.get)(face_globalid)
    tm = trimesh.Trimesh(vertices=vert, faces=face)
    vert = np.array(tm.vertices)

    def hull_2d(points, normal):
        best_axis = np.abs(np.eye(3).dot(normal)).argmax()
        axis = np.eye(3)[best_axis]
        d = points.dot(axis).reshape((-1, 1))
        axis_points = (points - d * axis)[:, list({0, 1, 2} - {best_axis})]
        c = spatial.ConvexHull(axis_points)
        order = np.where(axis.dot(normal) > 0, 1, -1) * np.where(best_axis == 1, -1, 1)
        return c.vertices[::order]

    if not tm.facets:
        faces = tm.faces.copy()
    else:
        rest = np.array(list(set(range(tm.faces.shape[0])) - set(np.concatenate(tm.facets))))
        tri = tm.faces[rest] if rest.shape[0] > 0 else np.array([])
        facets = []
        for i, facet in enumerate(tm.facets):
            point_idx = np.unique(tm.faces[facet])
            f = point_idx[hull_2d(tm.vertices[point_idx], tm.facets_normal[i])]
            facets.append(f[:: f.shape[0] // _MAX_HULL_FACE_VERTICES + 1])
        max_len = max(f.shape[0] for f in facets)
        facets = [np.pad(f, (0, max_len - f.shape[0]), "edge") for f in facets]
        if not tri.shape[0]:
            faces = np.array(facets)
        else:
            faces = np.concatenate([np.pad(tri, ((0, 0), (0, max_len - tri.shape[1])), "edge"), facets])

    fv = vert[faces, :]
    face_norm = np.cross(fv[:, 1, :] - fv[:, 0, :], fv[:, -1, :] - fv[:, 0, :])
    face_norm = face_norm / np.linalg.norm(face_norm, axis=1).reshape((-1, 1))

    r_face = np.roll(faces, 1, axis=1)
    face_edge = np.array([faces, r_face]).transpose((1, 2, 0))
    face_edge.sort(axis=2)
    flat = np.concatenate(face_edge)
    edge_face_norm = face_norm[np.repeat(np.arange(faces.shape[0]), faces.shape[1])]
    edge_map = collections.defaultdict(list)
    for i in range(flat.shape[0]):
        if flat[i][0] != flat[i][1]:
            edge_map[tuple(flat[i])].append(edge_face_norm[i])
    edges, edge_normals = [], []
    for k, v in edge_map.items():
        v = np.array(v)
        if len(v) > 2:
            v = np.unique(v, axis=0)[:2]
        elif len(v) == 1:
            continue
        edges.append(k)
        edge_normals.append(v)
    return dict(vert=vert, face=faces, face_normal=face_norm, edge=np.array(edges), edge_face_normal=np.array(edge_normals))


def _kbi(solref, solimp, pos: float, timestep: float):
    """MJX constraint._kbi (stiffness, damping and impedance of a constraint row)."""
    timeconst, dampratio = max(solref[0], 2 * timestep), solref[1]
    dmin, dmax = np.clip(solimp[0], mujoco.mjMINIMP, mujoco.mjMAXIMP), np.clip(solimp[1], mujoco.mjMINIMP, mujoco.mjMAXIMP)
    width, mid = max(mujoco.mjMINVAL, solimp[2]), np.clip(solimp[3], mujoco.mjMINIMP, mujoco.mjMAXIMP)
    power = max(1.0, solimp[4])
    k = 1 / (dmax * dmax * timeconst * timeconst * dampratio * dampratio)
    b = 2 / (dmax * timeconst)
    if solref[0] <= 0:
        k = -solref[0] / (dmax * dmax)
    if solref[1] <= 0:
        b = -solref[1] / dmax
    x = abs(pos) / width
    ia = (1.0 / mid ** (power - 1)) * x**power
    ib = 1 - (1.0 / (1 - mid) ** (power - 1)) * max(1 - x, 0.0) ** power
    imp = float(np.clip(dmin + (ia if x < mid else ib) * (dmax - dmin), dmin, dmax))
    if x > 1.0:
        imp = float(dmax)
    return float(k), float(b), imp


def contact_params(m: mujoco.MjModel, g1: int, g2: int):
    """Friction, solref, solimp and condim of a contact between two geoms, as MuJoCo and MJX mix
    them (``mj_contactParam``): the geom with the higher priority decides; at equal priority the
    friction is the larger one and solref/solimp are averaged with the geoms' ``solmix`` weights."""
    if m.geom_priority[g1] != m.geom_priority[g2]:
        hi = g1 if m.geom_priority[g1] > m.geom_priority[g2] else g2
        return m.geom_friction[hi].copy(), m.geom_solref[hi].copy(), m.geom_solimp[hi].copy(), int(m.geom_condim[hi])
    s1, s2 = float(m.geom_solmix[g1]), float(m.geom_solmix[g2])
    tiny = mujoco.mjMINVAL
    mix = s1 / (s1 + s2) if (s1 >= tiny and s2 >= tiny) else (0.5 if (s1 < tiny and s2 < tiny) else (0.0 if s1 < tiny else 1.0))
    r1, r2 = m.geom_solref[g1], m.geom_solref[g2]
    if r1[0] > 0 and r1[1] > 0 and r2[0] > 0 and r2[1] > 0:
        solref = mix * r1 + (1 - mix) * r2
    else:
        solref = np.minimum(r1, r2)
    solimp = mix * m.geom_solimp[g1] + (1 - mix) * m.geom_solimp[g2]
    return np.maximum(m.geom_friction[g1], m.geom_friction[g2]), solref, solimp, int(max(m.geom_condim[g1], m.geom_condim[g2]))


def _make_frame(a: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = np.array([0.0, 1.0, 0.0]) if -0.5 < a[1] < 0.5 else np.array([0.0, 0.0, 1.0])
    b = b - a * a.dot(b)
    b = b / np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)])


def _contact_pairs(m: mujoco.MjModel, d: mujoco.MjData, ignore=()):
    """(plane, mesh) pairs and (mesh, mesh) pairs to simulate, and the pairs skipped. ``ignore``: geoms that
    are simulated another way (the shapes of a Terrain)."""
    ignore = set(int(g) for g in ignore)
    colliding = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and g not in ignore]
    pairs, mm_pairs, skipped = [], [], []
    for ai, g1 in enumerate(colliding):
        for g2 in colliding[ai + 1 :]:
            mask = (m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])
            if not mask:
                continue
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            w1, w2 = m.body_weldid[b1], m.body_weldid[b2]
            if w1 == w2 or (m.body_parentid[w1] == w2 and w2 != 0) or (m.body_parentid[w2] == w1 and w1 != 0):
                continue  # same body or filtered parent-child
            t1, t2 = m.geom_type[g1], m.geom_type[g2]
            if t1 == mujoco.mjtGeom.mjGEOM_PLANE and t2 == mujoco.mjtGeom.mjGEOM_MESH and m.body_weldid[b1] == 0:
                pairs.append((g1, g2))
            elif t2 == mujoco.mjtGeom.mjGEOM_PLANE and t1 == mujoco.mjtGeom.mjGEOM_MESH and m.body_weldid[b2] == 0:
                pairs.append((g2, g1))
            elif t1 == mujoco.mjtGeom.mjGEOM_MESH and t2 == mujoco.mjtGeom.mjGEOM_MESH:
                mm_pairs.append((g1, g2))
            else:
                skipped.append((m.geom(g1).name or str(g1), m.geom(g2).name or str(g2)))
    return pairs, mm_pairs, skipped


MJX_PATCH = 1e-3  # MJX's plane-vs-mesh contact: only vertices within this depth of the deepest one are candidates
WIDE_PATCH = 0.02  # every penetrating vertex is a candidate (as native MuJoCo), for floors a foot sinks into


def export(m: mujoco.MjModel, params: np.ndarray | None = None, servo: bool = False, patch: float = MJX_PATCH,
           terrain=None) -> ModelSpec:
    """``params``: the full parameter rows (``pack_params``) of the batch of environments the step
    is to be generated for (see ``gen.Live``); without it the step takes any parameters.
    ``servo``: run the servo model inside the step (``ServoParams``).
    ``patch``: how far behind the deepest vertex of a foot a vertex may be and still be a contact
    candidate. MJX's 1 mm is the default (and what the tests against MJX need); on soft floors it
    leaves a tilted foot standing on one edge, where native MuJoCo keeps the whole sole."""
    S = mujoco
    _require(m.opt.integrator == S.mjtIntegrator.mjINT_EULER, "only the Euler integrator is supported")
    _require(m.opt.solver == S.mjtSolver.mjSOL_NEWTON, "only the Newton solver is supported")
    _require(m.opt.cone == S.mjtCone.mjCONE_PYRAMIDAL, "only pyramidal friction cones are supported")
    _require(m.opt.iterations == 1, "only opt.iterations == 1 (MJX's single-iteration path) is supported")
    damped = bool(np.any(m.dof_damping > 0))
    _require(
        not damped or bool(int(m.opt.disableflags) & int(S.mjtDisableBit.mjDSBL_EULERDAMP)),
        "implicit joint damping in the Euler integrator is not supported; disable eulerdamp",
    )
    allowed_disable = int(S.mjtDisableBit.mjDSBL_EULERDAMP)
    _require((int(m.opt.disableflags) & ~allowed_disable) == 0, "unsupported opt.disableflags")
    _require(m.opt.enableflags == 0, "unsupported opt.enableflags")
    _require(m.neq == 0 and m.ntendon == 0 and m.nmocap == 0, "equalities, tendons and mocap bodies are not supported")
    _require(m.ngravcomp == 0, "gravity compensation is not supported")
    _require(np.all(m.jnt_stiffness == 0), "joint springs are not supported")
    _require(np.all(np.isin(m.jnt_type, (S.mjtJoint.mjJNT_FREE, S.mjtJoint.mjJNT_HINGE))), "only free and hinge joints")
    _require(m.opt.noslip_iterations == 0, "noslip is not supported")
    _require(m.opt.density == 0 and m.opt.viscosity == 0 and not np.any(m.opt.wind), "fluid forces are not supported")
    _require(m.nu == 0 or np.all(m.actuator_trntype == S.mjtTrn.mjTRN_JOINT), "only joint transmissions")
    _require(np.all(m.actuator_dyntype == S.mjtDyn.mjDYN_NONE), "actuator dynamics are not supported")
    _require(np.all(m.actuator_gaintype == S.mjtGain.mjGAIN_FIXED), "only fixed actuator gains")
    _require(np.all(np.isin(m.actuator_biastype, (S.mjtBias.mjBIAS_NONE, S.mjtBias.mjBIAS_AFFINE))), "only affine actuator bias")

    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    nbody, nv, nq, nu, njnt = m.nbody, m.nv, m.nq, m.nu, m.njnt
    body_lastdof = np.full(nbody, -1)
    for b in range(1, nbody):
        if m.body_dofnum[b] > 0:
            body_lastdof[b] = m.body_dofadr[b] + m.body_dofnum[b] - 1
        else:
            body_lastdof[b] = body_lastdof[m.body_parentid[b]]

    act_jnt = m.actuator_trnid[:, 0]
    for a in range(nu):
        _require(m.jnt_type[act_jnt[a]] == S.mjtJoint.mjJNT_HINGE, "actuators must drive hinge joints")

    fric_dof = np.nonzero(m.dof_frictionloss > 0)[0]
    lim_jnt = np.nonzero((m.jnt_type == S.mjtJoint.mjJNT_HINGE) & (m.jnt_limited != 0))[0]

    pairs, mm_pairs, skipped = _contact_pairs(m, d, terrain.geoms if terrain is not None else ())
    pair = {k: [] for k in ("body", "gpos", "gquat", "plane_pos", "plane_n", "frame", "friction", "solref", "solimp", "invweight", "margin", "nvert", "vertadr")}
    verts = []
    vert_cursor = 0
    pair_geoms = []
    for gp, gm in pairs:
        friction, solref, solimp, cond = contact_params(m, gp, gm)
        _require(cond == 3, "only condim 3 contacts are supported")
        margin = max(m.geom_margin[gp], m.geom_margin[gm]) - max(m.geom_gap[gp], m.geom_gap[gm])
        normal = d.geom_xmat[gp].reshape(3, 3)[:, 2]
        f = friction[0]
        bw = m.body_invweight0[m.geom_bodyid[gp], 0] + m.body_invweight0[m.geom_bodyid[gm], 0]
        v = _hull_vertices(m, m.geom_dataid[gm])
        pair["body"].append(int(m.geom_bodyid[gm]))
        pair["gpos"].append(m.geom_pos[gm])
        pair["gquat"].append(m.geom_quat[gm])
        pair["plane_pos"].append(d.geom_xpos[gp])
        pair["plane_n"].append(normal)
        pair["frame"].append(_make_frame(normal).reshape(-1))
        pair["friction"].append([friction[0], friction[0]])  # MuJoCo: both tangent directions use friction[0]
        pair["solref"].append(solref)
        pair["solimp"].append(solimp)
        pair["invweight"].append((bw + f * f * bw) * 2 * f * f / m.opt.impratio)
        pair["margin"].append(margin)
        pair["nvert"].append(len(v))
        pair["vertadr"].append(vert_cursor)
        vert_cursor += len(v)
        verts.append(v)
        pair_geoms.append((gp, gm))
    npair = len(pairs)
    ntc = 0 if terrain is None else int(terrain.ntc)  # terrain contact points per foot (see Terrain)
    _require(npair > 0, "the model has no plane-vs-mesh contact pair")

    # packed inertia-matrix layout (MuJoCo's legacy qM): row i = (i, i), (i, parent), ..., root
    depth = np.zeros(nv, dtype=int)
    for i in range(nv):
        depth[i] = 0 if m.dof_parentid[i] < 0 else depth[m.dof_parentid[i]] + 1
    dof_madr = np.concatenate([[0], np.cumsum(depth + 1)])
    # mesh-vs-mesh pairs (MJX convex_convex); the side with fewer hull vertices comes first, as in MJX
    mm = {k: [] for k in ("body1", "body2", "mesh1", "mesh2", "swapped", "gpos1", "gquat1", "gpos2", "gquat2", "center1",
                          "center2", "half1", "half2", "friction", "solref", "solimp", "invweight", "margin")}
    cmesh_ids: list[int] = []
    cmeshes: list[dict] = []
    for g1, g2 in mm_pairs:
        _require(m.geom_priority[g1] == m.geom_priority[g2], "mesh-mesh pairs with different priorities are not supported")
        _require(
            np.allclose(m.geom_solref[g1], m.geom_solref[g2]) and np.allclose(m.geom_solimp[g1], m.geom_solimp[g2]),
            "mesh-mesh pairs with different solref/solimp are not supported",
        )
        _require(max(m.geom_condim[g1], m.geom_condim[g2]) == 3, "only condim 3 contacts are supported")
        friction = np.maximum(m.geom_friction[g1], m.geom_friction[g2])
        f = friction[0]
        bw = m.body_invweight0[m.geom_bodyid[g1], 0] + m.body_invweight0[m.geom_bodyid[g2], 0]
        for g in (g1, g2):
            if m.geom_dataid[g] not in cmesh_ids:
                cmesh_ids.append(int(m.geom_dataid[g]))
                cmeshes.append(_convex_mesh(m, m.geom_dataid[g]))
        t1, t2 = cmesh_ids.index(m.geom_dataid[g1]), cmesh_ids.index(m.geom_dataid[g2])
        swapped = cmeshes[t1]["vert"].shape[0] > cmeshes[t2]["vert"].shape[0]
        mm["body1"].append(int(m.geom_bodyid[g1])); mm["body2"].append(int(m.geom_bodyid[g2]))
        ga, gb, ta, tb = (g2, g1, t2, t1) if swapped else (g1, g2, t1, t2)
        mm["mesh1"].append(ta); mm["mesh2"].append(tb); mm["swapped"].append(int(swapped))
        mm["gpos1"].append(m.geom_pos[ga]); mm["gquat1"].append(m.geom_quat[ga])
        mm["gpos2"].append(m.geom_pos[gb]); mm["gquat2"].append(m.geom_quat[gb])
        for key, t in (("1", ta), ("2", tb)):
            v = cmeshes[t]["vert"]  # bounding box of the hull in the mesh frame
            mm["center" + key].append((v.max(axis=0) + v.min(axis=0)) / 2)
            mm["half" + key].append((v.max(axis=0) - v.min(axis=0)) / 2)
        mm["friction"].append([f, f])
        mm["solref"].append(m.geom_solref[g1]); mm["solimp"].append(m.geom_solimp[g1])
        mm["invweight"].append((bw + f * f * bw) * 2 * f * f / m.opt.impratio)
        mm["margin"].append(max(m.geom_margin[g1], m.geom_margin[g2]) - max(m.geom_gap[g1], m.geom_gap[g2]))
    nmm = len(mm_pairs)
    _require(nmm <= 1, "more than one mesh-vs-mesh contact pair is not supported")
    cm_fv = max((c["face"].shape[1] for c in cmeshes), default=1)
    cm = dict(nvert=[], vertadr=[], nface=[], faceadr=[], nedge=[], edgeadr=[])
    cm_vert, cm_face, cm_fnorm, cm_edge, cm_efn = [], [], [], [], []
    for c in cmeshes:
        face = np.pad(c["face"], ((0, 0), (0, cm_fv - c["face"].shape[1])), "edge")
        cm["nvert"].append(len(c["vert"])); cm["vertadr"].append(sum(len(x) for x in cm_vert))
        cm["nface"].append(len(face)); cm["faceadr"].append(sum(len(x) for x in cm_face))
        cm["nedge"].append(len(c["edge"])); cm["edgeadr"].append(sum(len(x) for x in cm_edge))
        cm_vert.append(c["vert"]); cm_face.append(face); cm_fnorm.append(c["face_normal"])
        cm_edge.append(c["edge"]); cm_efn.append(c["edge_face_normal"].reshape(len(c["edge"]), 6))

    # dof chain of every body that takes part in a contact, deepest dof first
    chain_bodies = list(dict.fromkeys(pair["body"] + mm["body1"] + mm["body2"]))
    chains = []
    for body in chain_bodies:
        chain, dd = [], body_lastdof[body]
        while dd >= 0:
            chain.append(int(dd))
            dd = m.dof_parentid[dd]
        chains.append(chain)
    maxchain = max(len(c) for c in chains)
    nchain = len(chains)
    chain_dofs = np.zeros((nchain, maxchain), dtype=int)
    for i, c in enumerate(chains):
        chain_dofs[i, : len(c)] = c
    # friction-loss rows have pos = 0, so their impedance terms are constants
    fric_D, fric_b = [], []
    for dd in fric_dof:
        k_, b_, imp_ = _kbi(m.dof_solref[dd], m.dof_solimp[dd], 0.0, m.opt.timestep)
        fric_D.append(1.0 / max(m.dof_invweight0[dd] * (1 - imp_) / imp_, mujoco.mjMINVAL))
        fric_b.append(b_)

    # dofs grouped by motion axis (a joint and its backlash twin share one), for the generated code
    ax = gen.axes(m)
    for dofs in ax.dofs:
        _require(len(dofs) == 1 or m.dof_armature[dofs].sum() > 0, "two joints about one line need armature on at least one")
    sizes = dict(
        NAX=len(ax.dofs), NMA=int(ax.madr[-1]), NTC=ntc, NLIVE=len(lim_jnt) + 4 * (4 + ntc) * npair + 16 * max(nmm, 1),
        NBODY=nbody, NQ=nq, NV=nv, NU=nu, NJNT=njnt, NFRIC=len(fric_dof), NLIM=len(lim_jnt), NPAIR=npair,
        NM=int(dof_madr[-1]), MAXCHAIN=int(maxchain), NCHAIN=nchain, NMM=nmm, OCV_N=len(OCV_TABLE),
        CM_FV=int(cm_fv), CM_MAXV=max(cm["nvert"], default=1), CM_MAXF=max(cm["nface"], default=1),
        CM_MAXE=max(cm["nedge"], default=1),
        MAXVERT=max(pair["nvert"]), NSENS=max(int(m.nsensordata), 1), NSITE=max(m.nsite, 1),
        OPT_LS_ITERATIONS=int(m.opt.ls_iterations),
    )
    scalars = dict(
        SRV_COPPER=COPPER_PER_K, con_patch=float(patch),
        opt_timestep=float(m.opt.timestep), opt_tolerance=float(m.opt.tolerance),
        opt_ls_tolerance=float(m.opt.ls_tolerance), stat_meaninertia=float(m.stat.meaninertia),
    )
    int_arrays = dict(
        body_parent=m.body_parentid, body_jntnum=m.body_jntnum, body_jntadr=m.body_jntadr, body_dofnum=m.body_dofnum,
        body_dofadr=m.body_dofadr, body_rootid=m.body_rootid, body_lastdof=body_lastdof,
        jnt_type=m.jnt_type, jnt_qposadr=m.jnt_qposadr, jnt_dofadr=m.jnt_dofadr, jnt_bodyid=m.jnt_bodyid,
        dof_bodyid=m.dof_bodyid, dof_parentid=m.dof_parentid,
        dof_axis=np.array(ax.of_dof), ax_parent=np.array(ax.parent), ax_Madr=np.array(ax.madr),
        ax_dof0=np.array([g[0] for g in ax.dofs]), ax_ndof=np.array([len(g) for g in ax.dofs]),
        act_qposadr=m.jnt_qposadr[act_jnt], act_dofadr=m.jnt_dofadr[act_jnt],
        act_ctrllimited=m.actuator_ctrllimited, act_forcelimited=m.actuator_forcelimited,
        fric_dof=fric_dof, lim_dof=m.jnt_dofadr[lim_jnt], lim_qposadr=m.jnt_qposadr[lim_jnt],
        act_fric=np.array([list(fric_dof).index(d) if d in fric_dof else -1 for d in m.jnt_dofadr[act_jnt]], dtype=int),
        pair_body=np.array(pair["body"]), pair_nvert=np.array(pair["nvert"]), pair_vertadr=np.array(pair["vertadr"]),
        site_bodyid=m.site_bodyid if m.nsite else np.zeros(1, int),
        dof_Madr=dof_madr, chain_dofs=chain_dofs, chain_len=np.array([len(c) for c in chains]),
        pair_chain=np.array([chain_bodies.index(b) for b in pair["body"]]),
        mm_body1=np.array(mm["body1"], dtype=int), mm_body2=np.array(mm["body2"], dtype=int),
        mm_chain1=np.array([chain_bodies.index(b) for b in mm["body1"]], dtype=int),
        mm_chain2=np.array([chain_bodies.index(b) for b in mm["body2"]], dtype=int),
        mm_mesh1=np.array(mm["mesh1"], dtype=int), mm_mesh2=np.array(mm["mesh2"], dtype=int),
        mm_swapped=np.array(mm["swapped"], dtype=int),
        cm_nvert=np.array(cm["nvert"], dtype=int), cm_vertadr=np.array(cm["vertadr"], dtype=int),
        cm_nface=np.array(cm["nface"], dtype=int), cm_faceadr=np.array(cm["faceadr"], dtype=int),
        cm_nedge=np.array(cm["nedge"], dtype=int), cm_edgeadr=np.array(cm["edgeadr"], dtype=int),
        cm_face=np.concatenate(cm_face).astype(int) if cm_face else np.zeros(1, int),
        cm_edge=np.concatenate(cm_edge).astype(int) if cm_edge else np.zeros(1, int),
    )
    real_arrays = dict(
        body_pos=m.body_pos, body_quat=m.body_quat,
        jnt_pos=m.jnt_pos, jnt_axis=m.jnt_axis, dof_invweight0=m.dof_invweight0,
        act_gear=m.actuator_gear[:, 0], act_bias0=m.actuator_biasprm[:, 0],
        act_ctrlrange=m.actuator_ctrlrange,
        fric_D=np.array(fric_D), fric_b=np.array(fric_b), fric_R=1.0 / np.array(fric_D),
        lim_margin=m.jnt_margin[lim_jnt],
        lim_solref=m.jnt_solref[lim_jnt], lim_solimp=m.jnt_solimp[lim_jnt],
        pair_gpos=np.array(pair["gpos"]), pair_gquat=np.array(pair["gquat"]),
        pair_plane_pos=np.array(pair["plane_pos"]), pair_plane_n=np.array(pair["plane_n"]),
        pair_frame=np.array(pair["frame"]), pair_solref=np.array(pair["solref"]), pair_solimp=np.array(pair["solimp"]),
        pair_margin=np.array(pair["margin"]),
        mesh_vert=np.concatenate(verts),
        mm_gpos1=np.array(mm["gpos1"]), mm_gquat1=np.array(mm["gquat1"]), mm_gpos2=np.array(mm["gpos2"]),
        mm_gquat2=np.array(mm["gquat2"]), mm_center1=np.array(mm["center1"]), mm_center2=np.array(mm["center2"]),
        mm_half1=np.array(mm["half1"]), mm_half2=np.array(mm["half2"]), mm_friction=np.array(mm["friction"]),
        mm_solref=np.array(mm["solref"]), mm_solimp=np.array(mm["solimp"]), mm_invweight=np.array(mm["invweight"]),
        mm_margin=np.array(mm["margin"]),
        cm_vert=np.concatenate(cm_vert) if cm_vert else np.zeros(3), cm_fnorm=np.concatenate(cm_fnorm) if cm_fnorm else np.zeros(3),
        cm_efn=np.concatenate(cm_efn) if cm_efn else np.zeros(6),
        site_pos=m.site_pos if m.nsite else np.zeros(3), site_quat=m.site_quat if m.nsite else np.array([1.0, 0, 0, 0]),
        ocv_table=np.array(OCV_TABLE),
    )

    # per-environment parameters (see param_values)
    layout = param_values(m, pair_geoms, lim_jnt)
    slices, cursor = {}, 0
    for name, arr in layout.items():
        slices[name] = slice(cursor, cursor + arr.size)
        cursor += arr.size
    default_params = np.concatenate(list(layout.values()))

    if terrain is not None:
        # what lies on the floor (terrain.py): each foot's convex hull as faces, and the grid of shapes
        _require(all(np.allclose(n, [0, 0, 1]) for n in pair["plane_n"]), "terrain needs a level floor plane")
        _require(not np.any(pair["margin"]), "terrain contacts have no margin")
        hull_ids = list(dict.fromkeys(int(m.geom_dataid[gm]) for _, gm in pairs))
        hulls = [TR.hull_faces(_convex_mesh(m, i)) for i in hull_ids]
        packed = terrain.pack(max(h["reach"] for h in hulls))
        sizes.update(packed["sizes"], TF_FV=max(h["fv"].shape[1] for h in hulls), TF_MAXF=max(len(h["fn"]) for h in hulls))
        scalars.update(packed["scalars"], TER_LINE=TR.LINE_CONTACT)
        vadr = np.concatenate([[0], np.cumsum([len(h["vert"]) for h in hulls])])
        fadr = np.concatenate([[0], np.cumsum([len(h["fn"]) for h in hulls])])
        int_arrays.update(
            pair_tmesh=np.array([hull_ids.index(int(m.geom_dataid[gm])) for _, gm in pairs]),
            tf_nface=np.array([len(h["fn"]) for h in hulls]), tf_faceadr=fadr[:-1],
            tf_fnv=np.concatenate([h["fnv"] for h in hulls]),
            tf_fv=np.concatenate([np.pad(h["fv"] + vadr[i], ((0, 0), (0, sizes["TF_FV"] - h["fv"].shape[1])), "edge") for i, h in enumerate(hulls)]),
            tf_axes=np.concatenate([h["axes"] for h in hulls]),
        )
        real_arrays.update(
            tf_vert=np.concatenate([h["vert"] for h in hulls]), tf_fn=np.concatenate([h["fn"] for h in hulls]),
            tf_fo=np.concatenate([h["fo"] for h in hulls]), tf_center=np.concatenate([h["center"] for h in hulls]),
            tf_half=np.concatenate([h["half"] for h in hulls]),
        )
    ints = {k: np.asarray(v).reshape(-1) for k, v in int_arrays.items()}
    reals = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in real_arrays.items()}
    if params is None:
        live = gen.Live.general(slices, cursor)
    else:
        params = np.atleast_2d(np.asarray(params, dtype=np.float64))
        _require(params.shape[1] == cursor, f"parameter rows have {params.shape[1]} entries, the model's have {cursor}")
        live = gen.Live.specialized(slices, params)
    smooth = gen.generate_smooth(m, ax, live)
    solver = gen_solve.generate_solver(m, sizes, ints, reals, ax, smooth, _kbi, live, servo=servo)
    cuts = {c: gen_solve.generate_solver(m, sizes, ints, reals, ax, smooth, _kbi, live, cut=c, servo=servo) for c in ("smooth", "pick", "newton")}
    return ModelSpec(
        sizes=sizes, scalars=scalars, int_arrays=ints, real_arrays=reals,
        sensor_code=_sensor_code(m, pair_geoms, ntc), skipped_pairs=skipped, nparam=cursor,
        default_params=default_params, param_slices=slices, live=live, convex_meshes=cmeshes,
        step_parts=dict(
            kin=smooth.kin_lines, dyn=smooth.dyn_lines, solve=solver, sensor=smooth.sensor_lines, debug=smooth.debug_lines,
            dyn_outputs=[v.s for v in smooth.MA + smooth.bias + [c for k in smooth.cdofA for c in k] if not v.is_const],
            **{"solve:" + c: lines for c, lines in cuts.items()},
        ),
        axes=ax, pair_geoms=pair_geoms, lim_jnt=lim_jnt, timestep=float(m.opt.timestep), impratio=float(m.opt.impratio),
        servo=servo, terrain=terrain,
    )


def step_code(spec: ModelSpec, upto: str = "solve") -> str:
    """``gen_step``: the step up to the solved acceleration, generated for this model as one
    straight-line function so values flow from stage to stage without passing through memory.
    ``upto`` (kin, collide, dyn, solve) cuts it short, for profiling."""
    p = spec.step_parts
    stages = ["kin", "collide", "dyn", "solve"]
    n = stages.index(upto.split(":")[0])
    out = ["// generated by metal_mjx/gen.py and gen_solve.py for this model",
           "FN void gen_step(TP Work& w, PARP par, PARP ter, PARP tenv, int want_sensors) {"]
    out += p["kin"]
    if n >= 1:
        out += ["  collide(w, ter, tenv);", "#if NMM > 0", "  collide_mm(w);", "#endif"]
    if n >= 2:
        out += p["dyn"]
    if n == 2:  # profiling: keep the stage's results alive
        out.append("  w.qacc[0] = " + " + ".join(p["dyn_outputs"]) + ";")
    if n >= 3:
        out += p[upto]
        out += ["  if (want_sensors) {"] + ["  " + ln for ln in p["sensor"]] + ["  }"]
        out += ["#ifdef MM_KEEP_DEBUG"] + p["sensor"] + p["debug"] + ["#endif"]
    out.append("}")
    return "\n".join(out) + "\n"


# The parameter blocks of the first version of this engine; the recorded MJX references (tests/*.npz)
# hold these, and the current layout starts with them.
LEGACY_PARAMS = ("body_mass", "body_ipos", "frictionloss", "armature", "qpos0", "kp")


def body_inertia6(m: mujoco.MjModel) -> np.ndarray:
    """Each body's inertia tensor about its centre of mass in the body frame, (nbody, 6) = xx, yy, zz, xy, xz, yz:
    MuJoCo's principal moments ``body_inertia`` turned by ``body_iquat``."""
    q = m.body_iquat / np.linalg.norm(m.body_iquat, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)
    I = np.einsum("bik,bk,bjk->bij", R, m.body_inertia, R)
    return np.stack([I[:, 0, 0], I[:, 1, 1], I[:, 2, 2], I[:, 0, 1], I[:, 0, 2], I[:, 1, 2]], axis=1)


def param_values(m: mujoco.MjModel, pair_geoms, lim_jnt, servo: ServoParams | None = None) -> dict[str, np.ndarray]:
    """The per-environment parameters of model ``m`` by name, in packed order. ``servo``: this
    environment's servo and battery (read only by a step exported with ``servo=True``).

    ``con`` holds four numbers per foot-floor pair: the friction coefficient, the contact
    stiffness and damping (``_kbi`` of the pair's mixed solref; the impedance curve ``solimp``
    stays the base model's) and the pair's approximate inverse weight for the pyramidal cone.
    """
    con = []
    for gp, gm in pair_geoms:
        friction, solref, solimp, _ = contact_params(m, gp, gm)
        k, b, _ = _kbi(solref, solimp, 0.0, m.opt.timestep)
        f = float(friction[0])
        bw = m.body_invweight0[m.geom_bodyid[gp], 0] + m.body_invweight0[m.geom_bodyid[gm], 0]
        con.append([f, k, b, (bw + f * f * bw) * 2 * f * f / m.opt.impratio])
    vals = dict(
        body_mass=m.body_mass, body_ipos=m.body_ipos, frictionloss=m.dof_frictionloss, armature=m.dof_armature,
        qpos0=m.qpos0, kp=m.actuator_gainprm[:, 0],
        body_inertia=body_inertia6(m), damping=m.dof_damping, gravity=m.opt.gravity,
        act_b1=m.actuator_biasprm[:, 1], act_b2=m.actuator_biasprm[:, 2], frc_range=m.actuator_forcerange,
        lim_range=m.jnt_range[lim_jnt], con=np.array(con), servo=(servo or ServoParams()).array(),
    )
    return {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in vals.items()}


def pack_params(spec: ModelSpec, m: mujoco.MjModel, servo: ServoParams | None = None) -> np.ndarray:
    """The packed per-environment parameters of a (randomized) copy of the model."""
    return np.concatenate(list(param_values(m, spec.pair_geoms, spec.lim_jnt, servo).values()))


def load_reference(spec: ModelSpec, path) -> dict:
    """A recorded MJX reference (tests/*.npz) with its parameters in the current layout."""
    z = dict(np.load(path))
    z["params"] = legacy_params(spec, z["params"])
    return z


def legacy_params(spec: ModelSpec, old: np.ndarray) -> np.ndarray:
    """Parameters recorded in the first layout (LEGACY_PARAMS only, e.g. tests/mjx_reference.npz) in the
    current one: everything else is the base model's, and the actuator bias follows the recorded gain."""
    old = np.asarray(old, dtype=np.float64)
    n = spec.param_slices[LEGACY_PARAMS[-1]].stop
    assert old.shape[-1] == n, (old.shape, n)
    out = np.broadcast_to(spec.default_params, old.shape[:-1] + (spec.nparam,)).copy()
    out[..., :n] = old
    out[..., spec.param_slices["act_b1"]] = -old[..., spec.param_slices["kp"]]
    return out


def _sensor_code(m: mujoco.MjModel, pair_geoms, ntc: int = 0) -> str:
    T = mujoco.mjtSensor
    lines = []
    _require(np.all(m.sensor_cutoff == 0), "sensor cutoffs are not supported")

    def out3(adr, expr):
        return [f"  sens[{adr + k}] = {expr}[{k}];" for k in range(3)]

    for i in range(m.nsensor):
        t, adr, oid = m.sensor_type[i], int(m.sensor_adr[i]), int(m.sensor_objid[i])
        name = m.sensor(i).name
        lines.append(f"  // {name}")
        site_types = (T.mjSENS_GYRO, T.mjSENS_VELOCIMETER, T.mjSENS_ACCELEROMETER, T.mjSENS_FRAMEPOS, T.mjSENS_FRAMEQUAT,
                      T.mjSENS_FRAMEXAXIS, T.mjSENS_FRAMEYAXIS, T.mjSENS_FRAMEZAXIS, T.mjSENS_FRAMELINVEL, T.mjSENS_FRAMEANGVEL)
        if t in site_types:
            _require(m.sensor_objtype[i] == mujoco.mjtObj.mjOBJ_SITE, f"sensor {name}: only site sensors are supported")
            _require(m.sensor_reftype[i] in (mujoco.mjtObj.mjOBJ_UNKNOWN,) or m.sensor_refid[i] < 0, f"sensor {name}: reference frames are not supported")
            lines.append(f"  site_pose(w, {oid}, pos, mat, quat);")
            if t in (T.mjSENS_GYRO, T.mjSENS_VELOCIMETER, T.mjSENS_ACCELEROMETER, T.mjSENS_FRAMELINVEL, T.mjSENS_FRAMEANGVEL):
                lines.append(f"  site_spatial(w, {oid}, pos, w.cvel, ang, lin);")
            if t == T.mjSENS_GYRO:
                lines += ["  mat_t_vec(t3, mat, ang);"] + out3(adr, "t3")
            elif t == T.mjSENS_VELOCIMETER:
                lines += ["  mat_t_vec(t3, mat, lin);"] + out3(adr, "t3")
            elif t == T.mjSENS_ACCELEROMETER:
                lines += [
                    "  mat_t_vec(t3, mat, ang);", "  mat_t_vec(u3, mat, lin);", "  cross3(t3, t3, u3);",
                    f"  site_spatial(w, {oid}, pos, w.cacc, aang, alin);", "  mat_t_vec(u3, mat, alin);",
                ] + [f"  sens[{adr + k}] = u3[{k}] + t3[{k}];" for k in range(3)]
            elif t == T.mjSENS_FRAMEPOS:
                lines += out3(adr, "pos")
            elif t == T.mjSENS_FRAMEQUAT:
                lines += [f"  sens[{adr + k}] = quat[{k}];" for k in range(4)]
            elif t in (T.mjSENS_FRAMEXAXIS, T.mjSENS_FRAMEYAXIS, T.mjSENS_FRAMEZAXIS):
                col = {T.mjSENS_FRAMEXAXIS: 0, T.mjSENS_FRAMEYAXIS: 1, T.mjSENS_FRAMEZAXIS: 2}[t]
                lines += [f"  sens[{adr + k}] = mat[{k * 3 + col}];" for k in range(3)]
            elif t == T.mjSENS_FRAMELINVEL:
                lines += out3(adr, "lin")
            elif t == T.mjSENS_FRAMEANGVEL:
                lines += out3(adr, "ang")
        elif t == T.mjSENS_ACTUATORFRC:
            lines.append(f"  sens[{adr}] = w.act_force[{oid}];")
        elif t == T.mjSENS_CONTACT:
            if m.sensor_reftype[i] == mujoco.mjtObj.mjOBJ_BODY:  # a foot against anything on the floor's body
                match = [p for p, (gp, gm) in enumerate(pair_geoms) if gm == oid and m.geom_bodyid[gp] == m.sensor_refid[i]]
            else:
                geoms = {oid, int(m.sensor_refid[i])}
                match = [p for p, (gp, gm) in enumerate(pair_geoms) if {gp, gm} == geoms]
            _require(len(match) == 1 and int(m.sensor_dim[i]) == 1, f"sensor {name}: only 'found' contact sensors on a simulated plane/mesh pair")
            p = match[0]
            # (a foot on something lying on the floor is a foot on the floor: the pair's terrain points count)
            terms = " + ".join(f"(w.con_dist[{p * (4 + ntc) + k}] - pair_margin[{p}] < K(0) ? K(1) : K(0))" for k in range(4 + ntc))
            lines.append(f"  sens[{adr}] = {terms};")
        else:
            raise Unsupported(f"sensor {name}: type {int(t)} is not supported")
    return "\n".join(lines)


def _fmt_real(x: float) -> str:
    s = repr(float(x))
    if "e" not in s and "." not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s


def prelude(spec: ModelSpec, extra_defines: dict[str, int] | None = None) -> str:
    """Model sizes and constants as C; uses the CARR_I / CARR_R macros of the target."""
    out = []
    # NPARAM: size of an environment's row for the generated step (its live scalars); NPARAM_FULL and the
    # P_* offsets describe the full row, which the reference loops read
    for k, v in {**spec.sizes, **(extra_defines or {}), "NPARAM": spec.nlive, "NPARAM_FULL": spec.nparam}.items():
        out.append(f"#define {k} {int(v)}")
    if spec.servo:
        out.append("#define SERVO 1")
    for k, sl in spec.param_slices.items():
        out.append(f"#define P_{k.upper()} {sl.start}")
    for k, v in spec.scalars.items():
        out.append(f"#define {k} ((real)({_fmt_real(v)}))")
    for k, v in spec.int_arrays.items():
        out.append(f"CARR_I {k}[{max(len(v), 1)}] = {{{', '.join(str(int(x)) for x in v) or '0'}}};")
    for k, v in spec.real_arrays.items():
        out.append(f"CARR_R {k}[{max(len(v), 1)}] = {{{', '.join(_fmt_real(x) for x in v) or '0.0'}}};")
    return "\n".join(out) + "\n"


def linalg_code(spec: ModelSpec) -> str:
    """Straight-line sparse linear algebra for this model's dof tree (see core.h)."""
    nv = spec.sizes["NV"]
    parent = [int(x) for x in spec.int_arrays["dof_parentid"]]
    madr = [int(x) for x in spec.int_arrays["dof_Madr"]]
    out = []

    out += gen_solve.tree_linalg(nv, parent, madr, "m")
    out += gen_solve.axis_linalg(spec.axes)

    nchain, maxchain = spec.sizes["NCHAIN"], spec.sizes["MAXCHAIN"]
    chains = [
        [int(x) for x in spec.int_arrays["chain_dofs"][c * maxchain : c * maxchain + int(spec.int_arrays["chain_len"][c])]]
        for c in range(nchain)
    ]

    def per_pair(body):
        lines = []
        for p, chain in enumerate(chains):
            head = "if" if p == 0 else "else if"
            lines.append(f"  {head} (p == {p}) {{ " + body(chain) + " }")
        return lines

    out.append("FN void chain_dot6(int p, TP const real* cdof, TP const real* v, TP real* res) {")
    out += per_pair(
        lambda ch: " ".join(f"res[{k}] = " + " + ".join(f"cdof[{d * 6 + k}] * v[{d}]" for d in ch) + ";" for k in range(6))
    )
    out.append("}")
    out.append("FN void chain_add_cols(int p, TP const real* cdof, real sign, TP real* U) {")
    out += per_pair(
        lambda ch: " ".join(f"U[{d * 6 + k}] += sign * cdof[{d * 6 + k}];" for d in ch for k in range(6))
    )
    out.append("}")
    out.append("FN void chain_add_t(int p, TP const real* cdof, TP const real* w6, TP real* res) {")
    out += per_pair(
        lambda ch: " ".join(f"res[{d}] -= " + " + ".join(f"cdof[{d * 6 + k}] * w6[{k}]" for k in range(6)) + ";" for d in ch)
    )
    out.append("}")
    out.append("FN void chain_hess(int p, TP const real* cdof, TP const real* W, TP real* H) {")

    def hess(ch):
        stmts = []
        for a, d in enumerate(ch):
            buf = " ".join(
                f"real b{k} = " + " + ".join(f"W[{k * 6 + q}] * cdof[{d * 6 + q}]" for q in range(6)) + ";" for k in range(6)
            )
            adds = " ".join(
                f"H[{madr[d] + b - a}] += " + " + ".join(f"cdof[{ch[b] * 6 + k}] * b{k}" for k in range(6)) + ";"
                for b in range(a, len(ch))
            )
            stmts.append("{ " + buf + " " + adds + " }")
        return " ".join(stmts)

    out += per_pair(hess)
    out.append("}")
    return "\n".join(out)


def core_source(spec: ModelSpec, generated: bool = True, upto: str = "solve") -> str:
    """The physics core for this model. ``generated=False`` builds the generic reference loops
    instead of the code generated for this model (for tests); ``upto`` is passed to ``step_code``."""
    src = CORE.read_text().replace("/*SENSOR_CODE*/", spec.sensor_code)
    src = src.replace("/*GENERATED_LINALG*/", linalg_code(spec))
    if generated:
        src = "#define MM_GENERATED 1\n" + src.replace("/*GENERATED_STEP*/", step_code(spec, upto))
    return src


# Work fields exposed by the CPU debug entry point, in order, with their sizes.
def debug_fields(spec: ModelSpec) -> list[tuple[str, int]]:
    s = spec.sizes
    nb, nv, nu = s["NBODY"], s["NV"], s["NU"]
    ncon = s["NPAIR"] * (4 + s["NTC"])
    return [
        ("xpos", nb * 3), ("xquat", nb * 4), ("xipos", nb * 3), ("subtree_com", nb * 3), ("cinert", nb * 10),
        ("cdof", nv * 6), ("cdof_dot", nv * 6), ("cvel", nb * 6), ("qfrc_bias", nv),
        ("qfrc_smooth", nv), ("qacc_smooth", nv), ("act_force", nu), ("con_dist", ncon), ("con_pos", ncon * 3),
        ("qacc", nv), ("ter_frame", s["NPAIR"] * max(s["NTC"], 1) * 9),
    ]
