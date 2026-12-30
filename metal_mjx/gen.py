"""Generates the smooth dynamics of one model as straight-line code.

core.h's ``fwd_position`` and ``fwd_velocity`` are generic loops over bodies,
joints and dofs with index lookups, which is what a GPU thread is slowest at.
This module writes the same computation for one specific model as a flat list
of assignments: the kinematic tree is unrolled, every model constant is a
literal, and anything that folds away at generation time is never emitted (a
body offset of zero, a joint axis along z, an identity orientation). Identical
subexpressions are computed once, so two joints on one body about the same
axis (the duck's backlash joints) share their motion axis and the inertia-matrix
entries that follow from it.

The generated ``fwd_smooth(w, want_sensors)`` replaces ``fwd_position`` followed
by ``fwd_velocity``. It fills what later stages read: xpos, xquat, subtree_com
of each root, qfrc_bias, and per motion axis (see ``axes``) cdofA and the
packed inertia matrix MA; when sensors are wanted also cvel and cdof_dotA.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

MINVAL = 1e-15


def _lit(x: float) -> str:
    r = repr(float(x))
    return f"K({r})"


class V:
    """A value at generation time: a known constant, or the name of a C expression (times a
    literal factor ``k``, for a per-environment parameter that is a multiple of a live scalar)."""

    __slots__ = ("c", "s", "k")

    def __init__(self, c=None, s=None, k=1.0):
        self.c = c
        self.s = s
        self.k = k

    @property
    def is_const(self) -> bool:
        return self.c is not None

    def code(self) -> str:
        if self.is_const:
            return _lit(self.c)
        return self.s if self.k == 1.0 else f"({_lit(self.k)} * {self.s})"


class Live:
    """How the generated step gets each per-environment parameter.

    Every per-environment value held in a GPU thread costs time (spikes/03_param_cost.py: the
    step with all 430 parameters of the duck read per environment takes 1.2 times as long as
    with 177, and 0.8 times with none), and in any one batch of environments most of them do not
    differ, or differ together: a floor has one friction coefficient for both feet, a supply
    voltage scales all fourteen torque limits, a body's inertia tensor scales with its mass.
    So the step is generated for a batch. A parameter that is the same in every environment
    becomes a literal; parameters that are proportional to each other across the batch share one
    *live scalar*, each being a literal times it. An environment's row of the parameter buffer
    holds its live scalars and nothing else.

    ``general`` makes every parameter its own live scalar (the row is the full parameter vector):
    a kernel that takes any parameters, which is what the tests against MJX run.
    """

    def __init__(self, slices: dict, const: np.ndarray, value: np.ndarray, group: np.ndarray):
        self.slices = slices
        self.const = const  # per parameter: the same in every environment
        self.value = value  # the constant, or the factor on the live scalar
        self.group = group  # index of the live scalar (-1 for constants)
        self.n = int(group.max()) + 1 if len(group) else 0
        self.rep = np.array([int(np.flatnonzero(group == g)[0]) for g in range(self.n)], dtype=int)
        self.declared: set[int] = set()  # live scalars the code generated so far has read into a C scalar
        self.used: set[int] = set()

    @classmethod
    def general(cls, slices: dict, nparam: int) -> "Live":
        return cls(slices, np.zeros(nparam, dtype=bool), np.ones(nparam), np.arange(nparam))

    @classmethod
    def specialized(cls, slices: dict, params: np.ndarray, rtol: float = 1e-12) -> "Live":
        """For the batch whose full parameter rows are ``params`` (environments x parameters)."""
        P = np.asarray(params, dtype=np.float64)
        const = np.all(P == P[0], axis=0)
        value = np.where(const, P[0], 1.0)
        group = np.full(P.shape[1], -1)
        probe = np.unique(np.linspace(0, P.shape[0] - 1, 16).astype(int))
        cols, norms = [], []  # per group: its first member's column and that column's square
        members: list[list[int]] = []
        for i in np.flatnonzero(~const):
            col = P[:, i]
            big = np.abs(col).max()
            for g, c in enumerate(cols):
                a = float(col @ c) / norms[g]
                if np.abs(col[probe] - a * c[probe]).max() <= rtol * big and np.abs(col - a * c).max() <= rtol * big:
                    group[i], value[i] = g, a
                    members[g].append(i)
                    break
            else:
                group[i] = len(cols)
                cols.append(col)
                norms.append(float(col @ col))
                members.append([i])
        return cls(slices, const, value, group)

    def rows(self, params: np.ndarray, check: bool = True) -> np.ndarray:
        """The live scalars of environments with full parameter rows ``params`` (... x parameters)."""
        P = np.asarray(params, dtype=np.float64)
        S = P[..., self.rep] / self.value[self.rep]
        if check:
            fit = np.array(np.broadcast_to(self.value, P.shape))
            v = np.flatnonzero(~self.const)
            fit[..., v] = self.value[v] * S[..., self.group[v]]
            scale = np.abs(P).reshape(-1, P.shape[-1]).max(axis=0)
            bad = np.abs(fit - P) > 1e-6 * scale + 1e-30
            if bad.any():
                names = sorted({k for k, sl in self.slices.items() if bad[..., sl].any()})
                raise ValueError(f"these parameters do not fit the batch this step was generated for (blocks: {', '.join(names)})")
        return S

    # ---- access from the generators
    def _index(self, block: str, i: int) -> int:
        sl = self.slices[block]
        assert 0 <= i < sl.stop - sl.start, (block, i)
        return sl.start + i

    def _use(self, g: int, E=None) -> None:
        self.used.add(g)
        if E is not None and g not in self.declared:
            E.raw(f"  real s{g} = par[{g}];")
            self.declared.add(g)

    def v(self, block: str, i: int, E) -> V:
        """Parameter ``block[i]`` for Emitter ``E`` (the live scalar is read at function scope when first used)."""
        j = self._index(block, i)
        if self.const[j]:
            return V(c=float(self.value[j]))
        g = int(self.group[j])
        self._use(g, E)
        return V(s=f"s{g}", k=float(self.value[j]))

    def c(self, block: str, i: int, E=None) -> str:
        """Parameter ``block[i]`` as a C expression. Without ``E`` the caller declares the live
        scalars it used (``self.used``) at function scope itself."""
        j = self._index(block, i)
        if self.const[j]:
            return _lit(float(self.value[j]))
        g = int(self.group[j])
        self._use(g, E)
        return V(s=f"s{g}", k=float(self.value[j])).code()

    def is_const(self, block: str, i: int) -> bool:
        return bool(self.const[self._index(block, i)])

    def is_zero(self, block: str, i: int) -> bool:
        j = self._index(block, i)
        return bool(self.const[j] and self.value[j] == 0.0)


class Emitter:
    def __init__(self):
        self.lines: list[str] = []
        self.memo: dict[str, V] = {}
        self.n = 0

    def const(self, x) -> V:
        return V(c=float(x))

    def ref(self, name: str) -> V:
        return V(s=name)

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def tmp(self, expr: str) -> V:
        """A temporary holding ``expr`` (reused if the same expression was emitted before)."""
        v = self.memo.get(expr)
        if v is None:
            name = f"t{self.n}"
            self.n += 1
            self.lines.append(f"  real {name} = {expr};")
            v = V(s=name)
            self.memo[expr] = v
        return v

    def sumprod(self, terms) -> V:
        """sum of coef * product(factors); terms are (coef, [V, ...]). Constants are folded."""
        const = 0.0
        parts = []  # (coef, sorted factor names)
        for coef, factors in terms:
            names = []
            for f in factors:
                if f.is_const:
                    coef *= f.c
                else:
                    coef *= f.k
                    names.append(f.s)
            if coef == 0.0:
                continue
            if not names:
                const += coef
            else:
                parts.append((coef, tuple(sorted(names))))
        # merge equal products
        merged: dict[tuple, float] = {}
        for coef, names in parts:
            merged[names] = merged.get(names, 0.0) + coef
        parts = sorted(((c, n) for n, c in merged.items() if c != 0.0), key=lambda t: t[1])
        if not parts:
            return V(c=const)
        if len(parts) == 1 and const == 0.0 and parts[0][0] == 1.0 and len(parts[0][1]) == 1:
            return V(s=parts[0][1][0])
        out = []
        for coef, names in parts:
            prod = " * ".join(names)
            if coef == 1.0:
                out.append(f"+ {prod}")
            elif coef == -1.0:
                out.append(f"- {prod}")
            elif coef < 0:
                out.append(f"- {_lit(-coef)} * {prod}")
            else:
                out.append(f"+ {_lit(coef)} * {prod}")
        if const != 0.0:
            out.append(f"+ {_lit(const)}" if const > 0 else f"- {_lit(-const)}")
        expr = " ".join(out)
        expr = expr[2:] if expr.startswith("+ ") else "-" + expr[2:]
        return self.tmp(expr)

    # small helpers on top of sumprod
    def add(self, a: V, b: V) -> V:
        return self.sumprod([(1.0, [a]), (1.0, [b])])

    def sub(self, a: V, b: V) -> V:
        return self.sumprod([(1.0, [a]), (-1.0, [b])])

    def mul(self, a: V, b: V) -> V:
        return self.sumprod([(1.0, [a, b])])

    def scale(self, k: float, a: V) -> V:
        return self.sumprod([(k, [a])])

    def dot(self, a, b) -> V:
        return self.sumprod([(1.0, [x, y]) for x, y in zip(a, b)])

    def cross(self, a, b):
        return [
            self.sumprod([(1.0, [a[1], b[2]]), (-1.0, [a[2], b[1]])]),
            self.sumprod([(1.0, [a[2], b[0]]), (-1.0, [a[0], b[2]])]),
            self.sumprod([(1.0, [a[0], b[1]]), (-1.0, [a[1], b[0]])]),
        ]

    def vadd(self, a, b):
        return [self.add(x, y) for x, y in zip(a, b)]

    def vsub(self, a, b):
        return [self.sub(x, y) for x, y in zip(a, b)]

    def matvec(self, R, v):  # R: 9 values row-major
        return [self.dot(R[3 * i : 3 * i + 3], v) for i in range(3)]

    def consts(self, xs):
        return [self.const(x) for x in xs]

    def quat_mul(self, a, b):
        return [
            self.sumprod([(1, [a[0], b[0]]), (-1, [a[1], b[1]]), (-1, [a[2], b[2]]), (-1, [a[3], b[3]])]),
            self.sumprod([(1, [a[0], b[1]]), (1, [a[1], b[0]]), (1, [a[2], b[3]]), (-1, [a[3], b[2]])]),
            self.sumprod([(1, [a[0], b[2]]), (-1, [a[1], b[3]]), (1, [a[2], b[0]]), (1, [a[3], b[1]])]),
            self.sumprod([(1, [a[0], b[3]]), (1, [a[1], b[2]]), (-1, [a[2], b[1]]), (1, [a[3], b[0]])]),
        ]

    def quat_to_mat(self, q):
        w, x, y, z = q
        sp = self.sumprod
        return [
            sp([(1, [w, w]), (1, [x, x]), (-1, [y, y]), (-1, [z, z])]), sp([(2, [x, y]), (-2, [w, z])]), sp([(2, [x, z]), (2, [w, y])]),
            sp([(2, [x, y]), (2, [w, z])]), sp([(1, [w, w]), (-1, [x, x]), (1, [y, y]), (-1, [z, z])]), sp([(2, [y, z]), (-2, [w, x])]),
            sp([(2, [x, z]), (-2, [w, y])]), sp([(2, [y, z]), (2, [w, x])]), sp([(1, [w, w]), (-1, [x, x]), (-1, [y, y]), (1, [z, z])]),
        ]

    def mul_inert_vec(self, i, v):
        sp = self.sumprod
        return [
            sp([(1, [i[0], v[0]]), (1, [i[3], v[1]]), (1, [i[4], v[2]]), (-1, [i[8], v[4]]), (1, [i[7], v[5]])]),
            sp([(1, [i[3], v[0]]), (1, [i[1], v[1]]), (1, [i[5], v[2]]), (1, [i[8], v[3]]), (-1, [i[6], v[5]])]),
            sp([(1, [i[4], v[0]]), (1, [i[5], v[1]]), (1, [i[2], v[2]]), (-1, [i[7], v[3]]), (1, [i[6], v[4]])]),
            sp([(1, [i[8], v[1]]), (-1, [i[7], v[2]]), (1, [i[9], v[3]])]),
            sp([(1, [i[6], v[2]]), (-1, [i[8], v[0]]), (1, [i[9], v[4]])]),
            sp([(1, [i[7], v[0]]), (-1, [i[6], v[1]]), (1, [i[9], v[5]])]),
        ]

    def motion_cross(self, vel, v):
        a = self.cross(vel[:3], v[:3])
        b = self.cross(vel[:3], v[3:])
        c = self.cross(vel[3:], v[:3])
        return a + self.vadd(b, c)

    def force_cross(self, vel, f):
        a = self.cross(vel[:3], f[:3])
        b = self.cross(vel[3:], f[3:])
        c = self.cross(vel[:3], f[3:])
        return self.vadd(a, b) + c

    def store(self, target: str, v: V) -> None:
        self.lines.append(f"  {target} = {v.code()};")


@dataclasses.dataclass
class Axes:
    """Dofs grouped by motion axis.

    Two hinges on one body about the same line (a joint and its backlash twin)
    move the body the same way: their columns of the inertia matrix and of every
    contact Jacobian are equal. Such a pair is one *axis* with two dofs. The
    inertia matrix is then  M = P A P' + diag(armature)  with A over axes only
    (20 axes for the duck's 30 dofs, 145 packed entries instead of 285) and P
    the dof-to-axis map, and a solve with M or the Newton Hessian reduces to a
    solve with A plus a per-pair 2x2 elimination (``red_solve`` in the generated
    linear algebra).
    """

    dofs: list  # dofs of each axis: [d] or [d, d + 1]
    of_dof: list  # axis of each dof
    parent: list  # parent axis, -1 at a root
    madr: list  # start of each axis' row in the packed matrix (row k = (k, k), (k, parent), ..., root)


def axes(m: mujoco.MjModel) -> Axes:
    HINGE = mujoco.mjtJoint.mjJNT_HINGE
    groups: list[list[int]] = []
    of_dof = []
    for d in range(m.nv):
        j = int(m.dof_jntid[d])
        join = False
        if groups and m.jnt_type[j] == HINGE and len(groups[-1]) == 1 and groups[-1][0] == d - 1:
            pj = int(m.dof_jntid[d - 1])
            join = bool(
                m.jnt_type[pj] == HINGE and m.dof_bodyid[d - 1] == m.dof_bodyid[d]
                and np.array_equal(m.jnt_axis[pj], m.jnt_axis[j]) and np.array_equal(m.jnt_pos[pj], m.jnt_pos[j])
            )
        if join:
            groups[-1].append(d)
        else:
            groups.append([d])
        of_dof.append(len(groups) - 1)
    parent = [of_dof[m.dof_parentid[g[0]]] if m.dof_parentid[g[0]] >= 0 else -1 for g in groups]
    depth = []
    for k in range(len(groups)):
        depth.append(0 if parent[k] < 0 else depth[parent[k]] + 1)
    madr = [0]
    for k in range(len(groups)):
        madr.append(madr[-1] + depth[k] + 1)
    return Axes(dofs=groups, of_dof=of_dof, parent=parent, madr=madr)


def _same(a, b) -> bool:
    return all((x.is_const and y.is_const and x.c == y.c) or (not x.is_const and not y.is_const and x.s == y.s and x.k == y.k)
               for x, y in zip(a, b))


@dataclasses.dataclass
class Smooth:
    """The generated smooth dynamics: C statements, and the names of the values later code uses."""

    kin_lines: list  # kinematics; stores w.xpos and w.xquat (what collision reads)
    dyn_lines: list  # centre of mass, inertias, motion axes, inertia matrix, velocities, bias forces
    sensor_lines: list  # stores of what only the sensor stage reads
    debug_lines: list  # stores of the remaining stage outputs, for tests
    cdofA: list  # per axis, six V: its motion vector
    MA: list  # V per packed entry of the inertia matrix over axes
    bias: list  # V per dof
    com: dict  # root body -> three C names


def generate_smooth(m: mujoco.MjModel, ax: Axes, live: Live) -> Smooth:
    """The position and velocity stages of model ``m`` as straight-line C (see the module docstring).
    Per-environment parameters come through ``live``."""
    E = Emitter()
    nbody, nv = m.nbody, m.nv
    FREE = mujoco.mjtJoint.mjJNT_FREE
    nax = len(ax.dofs)

    # bodies that move (have a dof somewhere up the tree); the others have constant poses
    moving = [b for b in range(1, nbody) if _has_dof_ancestor(m, b)]

    pos = {0: E.consts([0, 0, 0])}
    quat = {0: E.consts([1, 0, 0, 0])}
    R = {0: E.consts([1, 0, 0, 0, 1, 0, 0, 0, 1])}
    anchor, axis = {}, {}

    # ---- kinematics (static bodies fold to constants)
    for k in range(3):
        E.store(f"w.xpos[{k}]", pos[0][k])
    for k in range(4):
        E.store(f"w.xquat[{k}]", quat[0][k])
    for b in range(1, nbody):
        par = int(m.body_parentid[b])
        p = E.vadd(pos[par], E.matvec(R[par], E.consts(m.body_pos[b])))
        q = E.quat_mul(quat[par], E.consts(m.body_quat[b]))
        joints = list(range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))
        for jj, j in enumerate(joints):
            qa = int(m.jnt_qposadr[j])
            if m.jnt_type[j] == FREE:
                p = [E.ref(f"w.qpos[{qa + k}]") for k in range(3)]
                E.raw(f"  real fq_n{j} = R_SQRT(w.qpos[{qa + 3}] * w.qpos[{qa + 3}] + w.qpos[{qa + 4}] * w.qpos[{qa + 4}] + "
                      f"w.qpos[{qa + 5}] * w.qpos[{qa + 5}] + w.qpos[{qa + 6}] * w.qpos[{qa + 6}]);")
                E.raw(f"  real fq_i{j} = K(1) / (fq_n{j} + (fq_n{j} == K(0) ? K(1e-6) : K(0)));")
                q = []
                for k in range(4):
                    E.raw(f"  w.qpos[{qa + 3 + k}] = w.qpos[{qa + 3 + k}] * fq_i{j};")
                    q.append(E.ref(f"w.qpos[{qa + 3 + k}]"))
                anchor[j] = p
                axis[j] = E.consts([0, 0, 1])
            else:  # hinge about a constant local axis through a constant local point
                jpos, jax = m.jnt_pos[j], m.jnt_axis[j]
                twin = jj > 0 and ax.of_dof[m.jnt_dofadr[j]] == ax.of_dof[m.jnt_dofadr[joints[jj - 1]]]
                if twin:  # same line as the previous joint: turning about it does not move its anchor
                    anchor[j] = anchor[joints[jj - 1]]
                elif np.any(jpos != 0):
                    Rb = E.quat_to_mat(q)
                    anchor[j] = E.vadd(p, E.matvec(Rb, E.consts(jpos)))
                else:
                    anchor[j] = p
                E.raw(f"  real ha{j} = K(0.5) * (w.qpos[{qa}] - {live.c('qpos0', qa, E)});")
                E.raw(f"  real hs{j} = R_SIN(ha{j});")
                E.raw(f"  real hc{j} = R_COS(ha{j});")
                s, c = E.ref(f"hs{j}"), E.ref(f"hc{j}")
                qloc = [c] + [E.scale(float(a), s) for a in jax]
                q = E.quat_mul(q, qloc)
                # the joint's own axis is unchanged by its rotation, so it can be read off the
                # orientation after this joint; if every later joint on the body turns about the
                # same axis, the body's final orientation serves too and is computed once
                later_parallel = all(np.allclose(m.jnt_axis[k], jax) for k in joints[jj + 1 :])
                axis[j] = ("final", jax) if later_parallel else E.matvec(E.quat_to_mat(q), E.consts(jax))
                if np.any(jpos != 0):
                    p = E.vsub(anchor[j], E.matvec(E.quat_to_mat(q), E.consts(jpos)))
        pos[b], quat[b] = p, q
        R[b] = E.quat_to_mat(q)
        for j in joints:
            if isinstance(axis[j], tuple):
                axis[j] = E.matvec(R[b], E.consts(axis[j][1]))
        for k in range(3):
            E.store(f"w.xpos[{b * 3 + k}]", p[k])
        for k in range(4):
            E.store(f"w.xquat[{b * 4 + k}]", q[k])

    n_kin = len(E.lines)

    # ---- inertial frames, subtree centre of mass of each root
    mass = {b: live.v("body_mass", b, E) for b in moving}
    xipos = {}
    for b in moving:
        ipos = [live.v("body_ipos", b * 3 + k, E) for k in range(3)]
        xipos[b] = E.vadd(pos[b], E.matvec(R[b], ipos))
    com = {}
    for root in sorted({int(m.body_rootid[b]) for b in moving}):
        members = [b for b in moving if m.body_rootid[b] == root]
        sm = E.sumprod([(1, [mass[b]]) for b in members])
        sp = [E.sumprod([(1, [mass[b], xipos[b][k]]) for b in members]) for k in range(3)]
        E.raw(f"  real cm_i{root} = K(1) / R_MAX({sm.code()}, MJ_MINVAL);")
        cm = []
        for k in range(3):
            E.raw(f"  real cm{root}_{k} = {sm.code()} < MJ_MINVAL ? {xipos[root][k].code()} : {sp[k].code()} * cm_i{root};")
            E.raw(f"  w.subtree_com[{root * 3 + k}] = cm{root}_{k};")
            cm.append(E.ref(f"cm{root}_{k}"))
        com[root] = cm

    # ---- body inertias about the root's centre of mass
    cinert = {}
    for b in moving:
        root = int(m.body_rootid[b])
        off = E.vsub(xipos[b], com[root])
        # the body's inertia tensor (per environment: xx, yy, zz, xy, xz, yz in the body frame) turned
        # into the world frame, R I R'
        I6 = [live.v("body_inertia", b * 6 + k, E) for k in range(6)]
        sym = ((0, 3, 4), (3, 1, 5), (4, 5, 2))
        Rb = R[b]
        RI = [[E.sumprod([(1, [Rb[3 * i + k], I6[sym[k][l]]]) for k in range(3)]) for l in range(3)] for i in range(3)]
        oo = E.dot(off, off)
        mm = mass[b]

        def rot(i, j, RI=RI, Rb=Rb):
            return [(1.0, [RI[i][l], Rb[3 * j + l]]) for l in range(3)]

        ci = [
            E.sumprod(rot(0, 0) + [(1, [mm, oo]), (-1, [mm, off[0], off[0]])]),
            E.sumprod(rot(1, 1) + [(1, [mm, oo]), (-1, [mm, off[1], off[1]])]),
            E.sumprod(rot(2, 2) + [(1, [mm, oo]), (-1, [mm, off[2], off[2]])]),
            E.sumprod(rot(0, 1) + [(-1, [mm, off[0], off[1]])]),
            E.sumprod(rot(0, 2) + [(-1, [mm, off[0], off[2]])]),
            E.sumprod(rot(1, 2) + [(-1, [mm, off[1], off[2]])]),
            E.mul(mm, off[0]), E.mul(mm, off[1]), E.mul(mm, off[2]), mm,
        ]
        cinert[b] = ci

    # ---- motion axis of each dof
    cdof = {}
    for b in moving:
        root = int(m.body_rootid[b])
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            da = int(m.jnt_dofadr[j])
            offv = E.vsub(com[root], anchor[j])
            if m.jnt_type[j] == FREE:
                for i in range(3):
                    cdof[da + i] = E.consts([0, 0, 0] + [1.0 if k == i else 0.0 for k in range(3)])
                    bax = [R[b][3 * k + i] for k in range(3)]
                    cdof[da + 3 + i] = bax + E.cross(bax, offv)
            else:
                cdof[da] = axis[j] + E.cross(axis[j], offv)
    for k in range(nax):
        for d in ax.dofs[k][1:]:
            assert _same(cdof[d], cdof[ax.dofs[k][0]]), "dofs grouped into one axis must share their motion vector"
    cdofA = [cdof[ax.dofs[k][0]] for k in range(nax)]

    # ---- composite inertias and the packed inertia matrix over axes (armature is not included)
    crb = {b: list(cinert[b]) for b in moving}
    for b in reversed(moving):
        par = int(m.body_parentid[b])
        if par in crb:
            crb[par] = [E.add(x, y) for x, y in zip(crb[par], crb[b])]
    MA = []
    for k in range(nax):
        i = ax.dofs[k][0]
        buf = E.mul_inert_vec(crb[int(m.dof_bodyid[i])], cdof[i])
        l = k
        while l >= 0:
            MA.append(E.dot(cdof[ax.dofs[l][0]], buf))
            l = ax.parent[l]

    # ---- velocities
    zero6 = E.consts([0] * 6)
    cvel = {0: zero6}
    cdof_dot = {}
    for b in moving:
        par = int(m.body_parentid[b])
        v = list(cvel.get(par, zero6))
        prev = None
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            da = int(m.jnt_dofadr[j])
            qv = lambda d: E.ref(f"w.qvel[{d}]")
            if m.jnt_type[j] == FREE:
                for i in range(3):
                    cdof_dot[da + i] = zero6
                v = [E.sumprod([(1, [v[k]])] + [(1, [cdof[da + i][k], qv(da + i)]) for i in range(3)]) for k in range(6)]
                for i in range(3, 6):
                    cdof_dot[da + i] = E.motion_cross(v, cdof[da + i])
                v = [E.sumprod([(1, [v[k]])] + [(1, [cdof[da + i][k], qv(da + i)]) for i in range(3, 6)]) for k in range(6)]
            else:
                if prev is not None and _same(cdof[da], cdof[prev]):
                    # same motion axis as the previous joint on this body: the extra velocity it
                    # added is along that axis, and an axis crossed with itself is zero
                    cdof_dot[da] = cdof_dot[prev]
                else:
                    cdof_dot[da] = E.motion_cross(v, cdof[da])
                v = [E.sumprod([(1, [v[k]]), (1, [cdof[da][k], qv(da)])]) for k in range(6)]
                prev = da
        cvel[b] = v

    # ---- bias forces (recursive Newton-Euler with zero joint acceleration)
    gravity = [live.v("gravity", k, E) for k in range(3)]
    cacc = {0: E.consts([0, 0, 0]) + [E.scale(-1.0, g) for g in gravity]}
    cfrc = {}
    for b in moving:
        par = int(m.body_parentid[b])
        base = cacc.get(par, cacc[0])
        dofs = range(m.body_dofadr[b], m.body_dofadr[b] + m.body_dofnum[b])
        a = [E.sumprod([(1, [base[k]])] + [(1, [cdof_dot[d][k], E.ref(f"w.qvel[{d}]")]) for d in dofs]) for k in range(6)]
        cacc[b] = a
        t1 = E.mul_inert_vec(cinert[b], a)
        t2 = E.mul_inert_vec(cinert[b], cvel[b])
        fc = E.force_cross(cvel[b], t2)
        cfrc[b] = [E.add(x, y) for x, y in zip(fc, t1)]
    for b in reversed(moving):
        par = int(m.body_parentid[b])
        if par in cfrc:
            cfrc[par] = [E.add(x, y) for x, y in zip(cfrc[par], cfrc[b])]
    bias = [E.dot(cdof[d], cfrc[int(m.dof_bodyid[d])]) for d in range(nv)]

    sensor, debug = Emitter(), Emitter()
    for k in range(3):
        sensor.store(f"w.gravity[{k}]", gravity[k])
    for b in moving:
        for k in range(6):
            sensor.store(f"w.cvel[{b * 6 + k}]", cvel[b][k])
    for k in range(nax):
        for d in ax.dofs[k][1:]:
            assert _same(cdof_dot[d], cdof_dot[ax.dofs[k][0]])
        for q in range(6):
            sensor.store(f"w.cdofA[{k * 6 + q}]", cdofA[k][q])
            sensor.store(f"w.cdof_dotA[{k * 6 + q}]", cdof_dot[ax.dofs[k][0]][q])
    for i, v in enumerate(MA):
        debug.store(f"w.MA[{i}]", v)
    for d in range(nv):
        debug.store(f"w.qfrc_bias[{d}]", bias[d])
    return Smooth(
        kin_lines=E.lines[:n_kin], dyn_lines=E.lines[n_kin:], sensor_lines=sensor.lines, debug_lines=debug.lines,
        cdofA=cdofA, MA=MA, bias=bias, com={r: [v.s for v in c] for r, c in com.items()},
    )


def _has_dof_ancestor(m, b) -> bool:
    while b > 0:
        if m.body_dofnum[b] > 0:
            return True
        b = m.body_parentid[b]
    return False
