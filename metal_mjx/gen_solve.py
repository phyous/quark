"""Generates the constraint stage of one model as straight-line code.

``dyn_solve(w)`` replaces core.h's ``make_constraint``, ``fwd_acceleration``
and ``solve`` (which stay as the readable reference). It computes the same
thing, MJX's single Newton iteration with an exact line search, arranged
around what a GPU thread is slow at: memory traffic and index lookups.

* Dofs are grouped into motion axes (``gen.Axes``): the inertia matrix and the
  Newton Hessian are factorized over axes, with a per-pair 2x2 elimination for
  a joint and its backlash twin.
* Rows on a single dof (friction loss, joint limits) are written out per dof
  with their constants as literals.
* A contact's four pyramid rows are never stored. With u the acceleration of
  the contact point for some joint acceleration, a row is  dir . u - aref  and
  the four directions are  n +- mu t1,  n +- mu t2, so the rows are four sums
  of three projections of u.
* The line search only walks rows that can act: every friction row, plus a
  compact list of the violated limits and the penetrating contacts' rows, and
  evaluates its three trial points per iteration in one pass over that list.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .gen import Axes
from .gen import _lit as L


def fmt_sum(terms) -> str | None:
    """C expression for sum(coef * expr) over (coef, expr) pairs; None if it is zero."""
    parts = []
    for c, e in terms:
        if c == 0:
            continue
        if c == 1:
            parts.append(f"+ {e}")
        elif c == -1:
            parts.append(f"- {e}")
        elif c > 0:
            parts.append(f"+ {L(c)} * {e}")
        else:
            parts.append(f"- {L(-c)} * {e}")
    if not parts:
        return None
    s = " ".join(parts)
    return s[2:] if s.startswith("+ ") else "-" + s[2:]


def factor_lines(n, parent, madr, A, Ainv) -> list[str]:
    """In-place L'DL factorization (MuJoCo mj_factorM) of a tree-sparse symmetric matrix in packed
    layout; ``A(i)`` and ``Ainv(k)`` give the C lvalue of a packed entry and of 1 / diagonal."""
    out = []
    for k in range(n - 1, -1, -1):
        kk = madr[k]
        out.append(f"{Ainv(k)} = K(1) / {A(kk)};")
        ki, i = kk + 1, parent[k]
        while i >= 0:
            ia, cnt = madr[i], madr[i + 1] - madr[i]
            out.append(f"{{ real t = {A(ki)} * {Ainv(k)}; " + " ".join(f"{A(ia + q)} -= {A(ki + q)} * t;" for q in range(cnt)) + f" {A(ki)} = t; }}")
            i = parent[i]
            ki += 1
    return out


def solve_lines(n, parent, madr, A, Ainv, x) -> list[str]:
    """x <- inv(A) x given the factorization (MuJoCo mj_solveLD)."""
    out = []
    for i in range(n - 1, -1, -1):
        a, j = madr[i] + 1, parent[i]
        stmts = []
        while j >= 0:
            stmts.append(f"{x(j)} -= {A(a)} * {x(i)};")
            a += 1
            j = parent[j]
        if stmts:
            out.append(" ".join(stmts))
    out.append(" ".join(f"{x(i)} *= {Ainv(i)};" for i in range(n)))
    for i in range(n):
        a, j = madr[i] + 1, parent[i]
        terms = []
        while j >= 0:
            terms.append(f"{A(a)} * {x(j)}")
            a += 1
            j = parent[j]
        if terms:
            out.append(f"{x(i)} -= " + " + ".join(terms) + ";")
    return out


def mul_lines(n, parent, madr, M, res, v) -> list[str]:
    """res = M v."""
    terms = {i: [f"{M(madr[i])} * {v(i)}"] for i in range(n)}
    for i in range(n):
        a, j = madr[i] + 1, parent[i]
        while j >= 0:
            terms[i].append(f"{M(a)} * {v(j)}")
            terms[j].append(f"{M(a)} * {v(i)}")
            a += 1
            j = parent[j]
    return [f"{res(i)} = " + " + ".join(terms[i]) + ";" for i in range(n)]


def red_diag_lines(ax: Axes, F, dg) -> list[str]:
    """F += the diagonal of the reduced system (see ``axis_linalg``)."""
    out = []
    for k, dofs in enumerate(ax.dofs):
        if len(dofs) == 2:
            a, b = dofs
            out.append(f"{F(ax.madr[k])} += {dg(a)} * {dg(b)} / ({dg(a)} + {dg(b)});")
        else:
            out.append(f"{F(ax.madr[k])} += {dg(dofs[0])};")
    return out


def red_solve_lines(ax: Axes, F, Finv, dg, g, x, y) -> list[str]:
    """x = inv(P A P' + diag(dg)) g given the factorization of the reduced matrix; y(k) is scratch."""
    n = len(ax.dofs)
    out = []
    for k, dofs in enumerate(ax.dofs):
        if len(dofs) == 2:
            a, b = dofs
            out.append(f"{y(k)} = ({g(a)} * {dg(b)} + {g(b)} * {dg(a)}) / ({dg(a)} + {dg(b)});")
        else:
            out.append(f"{y(k)} = {g(dofs[0])};")
    out += solve_lines(n, ax.parent, ax.madr, F, Finv, y)
    for k, dofs in enumerate(ax.dofs):
        if len(dofs) == 2:
            a, b = dofs
            out.append(f"{{ real xa = ({g(a)} - {g(b)} + {dg(b)} * {y(k)}) / ({dg(a)} + {dg(b)}); {x(a)} = xa; {x(b)} = {y(k)} - xa; }}")
        else:
            out.append(f"{x(dofs[0])} = {y(k)};")
    return out


def _arr(name):
    return lambda i: f"{name}[{i}]"


def tree_linalg(n: int, parent: list, madr: list, sfx: str) -> list[str]:
    """factor_<sfx>, solve_<sfx>, mul_<sfx> as functions on arrays."""
    out = [f"FN void factor_{sfx}(TP real* A, TP real* Ainv) {{"]
    out += ["  " + ln for ln in factor_lines(n, parent, madr, _arr("A"), _arr("Ainv"))] + ["}"]
    out.append(f"FN void solve_{sfx}(TP const real* A, TP const real* Ainv, TP real* x) {{")
    out += ["  " + ln for ln in solve_lines(n, parent, madr, _arr("A"), _arr("Ainv"), _arr("x"))] + ["}"]
    out.append(f"FN void mul_{sfx}(TP const real* M, TP real* res, TP const real* v) {{")
    out += ["  " + ln for ln in mul_lines(n, parent, madr, _arr("M"), _arr("res"), _arr("v"))] + ["}"]
    return out


def axis_linalg(ax: Axes) -> list[str]:
    """The reduction of a dof-space system to axes, as a function on arrays.

    For  (P A P' + diag(dg)) x = g : with y = P' x (per axis, the sum over its dofs),
    a pair (a, b) on axis k gives  (A y)_k + dg_a x_a = g_a  and  (A y)_k + dg_b x_b = g_b, so
        (A y)_k + e_k y_k = r_k,   e_k = dg_a dg_b / (dg_a + dg_b),   r_k = (g_a dg_b + g_b dg_a) / (dg_a + dg_b)
        x_a = (g_a - g_b + dg_b y_k) / (dg_a + dg_b),   x_b = y_k - x_a
    and an axis with one dof has e_k = dg_a, r_k = g_a, x_a = y_k.
    """
    n = len(ax.dofs)
    out = ["// x = inv(P A P' + diag(dg)) g, given the factorization of the reduced matrix; x may be g"]
    out.append("FN void red_solve(TP const real* F, TP const real* Finv, TP const real* dg, TP const real* g, TP real* x) {")
    out.append(f"  real y[{n}];")
    out += ["  " + ln for ln in red_solve_lines(ax, _arr("F"), _arr("Finv"), _arr("dg"), _arr("g"), _arr("x"), _arr("y"))]
    out.append("}")
    return out


class _ConstFrame:
    """Contact frame known at generation time (a static plane): rows n, t1, t2. The friction
    coefficient ``mu`` is the name of a run-time scalar (it differs per environment)."""

    def __init__(self, frame9, mu: str):
        self.f = np.asarray(frame9, dtype=float).reshape(3, 3)
        self.mu = mu

    def dot(self, i, z):
        e = fmt_sum([(self.f[i, k], z[k]) for k in range(3)])
        if e is None:
            return "K(0.0)"
        return e if i == 0 else f"{self.mu} * ({e})"

    def wrench(self, i, o):
        r = self.f[i]
        cr = [fmt_sum([(r[2], o[1]), (-r[1], o[2])]), fmt_sum([(r[0], o[2]), (-r[2], o[0])]), fmt_sum([(r[1], o[0]), (-r[0], o[1])])]
        if i == 0:
            return cr + [L(x) if x != 0 else None for x in r]
        lin = [None if x == 0 else (self.mu if x == 1 else f"{self.mu} * {L(x)}") for x in r]
        return [None if e is None else f"{self.mu} * ({e})" for e in cr] + lin


class _VarFrame:
    """Contact frame computed at run time (two moving bodies, or a foot on something lying on the floor): nine
    entries of a C array from ``offset`` (a number, or a C expression). ``mu``: the two tangents' friction
    coefficients, or the name of a run-time scalar that holds the coefficient of both."""

    def __init__(self, name, mu, offset: int = 0):
        self.name = name
        self.off = offset
        self.mu = mu if isinstance(mu, str) else [1.0, float(mu[0]), float(mu[1])]

    def _scaled(self, i, e):
        if i == 0:
            return e
        if isinstance(self.mu, str):
            return f"{self.mu} * {e}"
        return e if self.mu[i] == 1.0 else f"{L(self.mu[i])} * {e}"

    def at(self, k):
        return f"{self.name}[{self.off} + {k}]" if isinstance(self.off, str) else f"{self.name}[{self.off + k}]"

    def dot(self, i, z):
        return self._scaled(i, f"({self.at(3 * i)} * {z[0]} + {self.at(3 * i + 1)} * {z[1]} + {self.at(3 * i + 2)} * {z[2]})")

    def wrench(self, i, o):
        r = [self.at(3 * i + k) for k in range(3)]
        cr = [f"({o[1]} * {r[2]} - {o[2]} * {r[1]})", f"({o[2]} * {r[0]} - {o[0]} * {r[2]})", f"({o[0]} * {r[1]} - {o[1]} * {r[0]})"]
        return [self._scaled(i, e) for e in cr + r]


def generate_solver(m: mujoco.MjModel, sizes: dict, ints: dict, reals: dict, ax: Axes, smooth, kbi, live, cut: str = "",
                    servo: bool = False) -> list[str]:
    """C statements of the constraint stage for model ``m``, to follow the generated smooth
    dynamics (``smooth``, a gen.Smooth) in one function, whose values they use by name.
    Per-environment parameters come through ``live`` (a gen.Live). ``servo``: the servo model runs
    in the step (model.py ServoParams; core.h servo_pre and servo_post are the reference).

    Vectors over dofs and axes and the packed matrices are individual scalars (qf12, F87, ...), not
    arrays: a thread-local array costs a memory access per use, a scalar is the compiler's to keep
    in a register. ``kbi`` is model._kbi. ``cut`` (smooth, pick, newton) ends the stage early with
    what it has so far as the answer; that is for profiling only.
    """
    nv, nu, nax = m.nv, m.nu, len(ax.dofs)
    npair, nmm, nma = sizes["NPAIR"], sizes["NMM"], ax.madr[-1]
    ntc = sizes.get("NTC", 0)  # terrain contact points per foot-floor pair, after its four plane points
    npc = 4 + ntc
    out: list[str] = []
    live.used = set()  # the live scalars this stage reads; those not yet in a C scalar are declared in front of it
    P = live.c

    def emit(line, indent="  "):
        out.append(indent + line)

    def block(lines, indent="  "):
        for ln in lines:
            out.append(indent + ln)

    def sc(prefix):
        return lambda i: f"{prefix}{i}"

    def decl(prefix, n, init=None):
        emit("real " + ", ".join(f"{prefix}{i}" + (f" = {init}" if init else "") for i in range(n)) + ";")

    qf, qs, qa, g0, gr, dg, sd = sc("qf"), sc("qs"), sc("qa"), sc("g0_"), sc("gr"), sc("dg"), sc("sd")
    F, Fi, ry, va, ta = sc("F"), sc("Fi"), sc("ry"), sc("va"), sc("ta")
    arm_c: dict[int, str] = {}  # armature of each dof: a literal or a C scalar (set where the stage starts)
    arm = lambda d: arm_c[d]

    def cterm(k, q, other):
        """(coef, expr) for cdofA[k][q] * other."""
        v = smooth.cdofA[k][q]
        return (v.c, other) if v.is_const else (1.0, f"{v.s} * {other}")

    def s6(dst, sch, vec):
        """dst(0..5) = sum over signed axes of cdofA[k] * (sum of vec over the axis' dofs)."""
        lines = ["{"]
        for k, _ in sch:
            lines.append(f"  real cv{k} = " + " + ".join(vec(d) for d in ax.dofs[k]) + ";")
        for q in range(6):
            e = fmt_sum([(sg * c, x) for (k, sg) in sch for (c, x) in [cterm(k, q, f"cv{k}")]])
            lines.append(f"  {dst(q)} = {e or 'K(0.0)'};")
        lines.append("}")
        return lines

    def chain_add_t(sch, wr, grad):
        """grad(d) -= sign * cdofA[k] . wr for the dofs of each signed axis."""
        lines = []
        for k, sg in sch:
            e = fmt_sum([cterm(k, q, wr(q)) for q in range(6)])
            op = "-=" if sg > 0 else "+="
            lines.append(f"{{ real t = {e}; " + " ".join(f"{grad(d)} {op} t;" for d in ax.dofs[k]) + " }")
        return lines

    def chain_hess(ch, W, Fm):
        """Fm += C' W C inside the packed sparsity; ch = axes of one chain, deepest first; W(a, b), a <= b."""
        lines = []
        for ai, k in enumerate(ch):
            lines.append("{")
            for i in range(6):
                e = fmt_sum([cterm(k, j, W(min(i, j), max(i, j))) for j in range(6)])
                lines.append(f"  real b{i} = {e or 'K(0.0)'};")
            for bi in range(ai, len(ch)):
                e = fmt_sum([cterm(ch[bi], i, f"b{i}") for i in range(6)])
                if e:
                    lines.append(f"  {Fm(ax.madr[k] + bi - ai)} += {e};")
            lines.append("}")
        return lines

    def chain_axes(c):
        dofs = [int(x) for x in ints["chain_dofs"][c * sizes["MAXCHAIN"] : c * sizes["MAXCHAIN"] + int(ints["chain_len"][c])]]
        return list(dict.fromkeys(ax.of_dof[d] for d in dofs))

    def impedance(solref, solimp, pos="pos"):
        dmin, dmax = (float(np.clip(solimp[i], mujoco.mjMINIMP, mujoco.mjMAXIMP)) for i in (0, 1))
        width = max(mujoco.mjMINVAL, float(solimp[2]))
        mid = float(np.clip(solimp[3], mujoco.mjMINIMP, mujoco.mjMAXIMP))
        power = max(1.0, float(solimp[4]))
        return f"impedance({pos}, {L(dmin)}, {L(dmax)}, {L(width)}, {L(mid)}, {L(power)})"

    # ---- the contact sets: plane pairs act on one chain, mesh-vs-mesh pairs on the difference of two
    contacts = []
    for p in range(npair):
        # friction, stiffness, damping and inverse weight of a foot-floor pair are per environment
        # (the scalars mu_p, ck_p, cb_p, cw_p, read from the parameter row below)
        ch = chain_axes(int(ints["pair_chain"][p]))
        # the plane's frame for the four plane points; a terrain point's own frame is written by collide
        plane = _ConstFrame(reals["pair_frame"][p * 9 : p * 9 + 9], f"mu_p{p}")
        contacts.append(dict(
            tag=f"p{p}", sch=[(k, 1) for k in ch], chain=ch, dist=lambda ci, p=p: f"w.con_dist[{p * npc + ci}]",
            pos=lambda ci, q, p=p: f"w.con_pos[{(p * npc + ci) * 3 + q}]", margin=float(reals["pair_margin"][p]),
            root=int(m.body_rootid[int(ints["pair_body"][p])]), k=f"ck_p{p}", b=f"cb_p{p}",
            imp=impedance(reals["pair_solref"][p * 2 : p * 2 + 2], reals["pair_solimp"][p * 5 : p * 5 + 5]),
            invw=f"cw_p{p}", n=npc, frames=[plane] * 4, mm=None, pair=p,
        ))
    for q_ in range(nmm):
        c1, c2 = chain_axes(int(ints["mm_chain1"][q_])), chain_axes(int(ints["mm_chain2"][q_]))
        sch = [(k, 1) for k in c2 if k not in c1] + [(k, -1) for k in c1 if k not in c2]
        k_, b_, _ = kbi(reals["mm_solref"][q_ * 2 : q_ * 2 + 2], reals["mm_solimp"][q_ * 5 : q_ * 5 + 5], 0.0, m.opt.timestep)
        contacts.append(dict(
            tag=f"m{q_}", sch=sch, chain=None, dist=lambda ci, q_=q_: f"w.mm_dist[{q_ * 4 + ci}]",
            pos=lambda ci, q, q_=q_: f"w.mm_pos[{(q_ * 4 + ci) * 3 + q}]", margin=float(reals["mm_margin"][q_]),
            root=int(m.body_rootid[int(ints["mm_body2"][q_])]), k=L(k_), b=L(b_),
            imp=impedance(reals["mm_solref"][q_ * 2 : q_ * 2 + 2], reals["mm_solimp"][q_ * 5 : q_ * 5 + 5]),
            invw=L(float(reals["mm_invweight"][q_])), n=4,
            frames=[_VarFrame(f"fr_m{q_}", reals["mm_friction"][q_ * 2 : q_ * 2 + 2])] * 4, mm=q_, pair=None,
        ))

    def point(sv, o):
        """Linear part of spatial vector sv at offset o from the centre of mass: lin + ang x o."""
        return [f"{sv(3)} + {sv(1)} * {o[2]} - {sv(2)} * {o[1]}", f"{sv(4)} + {sv(2)} * {o[0]} - {sv(0)} * {o[2]}",
                f"{sv(5)} + {sv(0)} * {o[1]} - {sv(1)} * {o[0]}"]

    def groups(c):
        """The points of a contact set, as (opening C line or None, point): the four points whose frame is the
        set's own each on their own, then a foot's terrain points as ONE loop body over the slots (variables ti,
        tc = the slot's contact index, tf = where its frame starts). A point: its distance and position as C
        expressions, its frame, and ``ci`` (None for the loop body, whose D, kip and damping term are worked out
        again at each stage instead of held in scalars).

        Why a loop for the terrain points, when everything else here is straight-line code: a foot is seldom
        on anything, and what matters is what the points cost when they are idle. As four more straight-line
        points per foot, with their D, kip and damping terms held in scalars like the plane points', the whole
        environment step took 8% longer with nothing on any floor; as one loop body per stage behind a flag
        (``tany``: is this foot on anything), 5 to 6% (measured interleaved on a busy machine, to about 1%)."""
        out = [(None, dict(ci=ci, dist=c["dist"](ci), pos=lambda q, ci=ci: c["pos"](ci, q), frame=c["frames"][ci])) for ci in range(4)]
        if c["n"] > 4:
            p_ = c["pair"]
            head = f"if (tany_p{p_}) for (int ti = 0; ti < {ntc}; ti++) {{ int tc = {p_ * npc + 4} + ti, tf = ({p_ * ntc} + ti) * 9;"
            out.append((head, dict(ci=None, dist="w.con_dist[tc]", pos=lambda q: f"w.con_pos[tc * 3 + {q}]",
                                   frame=_VarFrame("w.ter_frame", f"mu_p{p_}", "tf"))))
        return out

    def offsets(c, pt):
        return " ".join(f"real o{q} = {pt['pos'](q)} - {smooth.com[c['root']][q]};" for q in range(3))

    O = ["o0", "o1", "o2"]

    # ------------------------------------------------------------------ applied forces
    for d in range(nv):
        e = P("armature", d)
        if e.startswith("("):  # a literal times a live scalar, used many times below: compute it once
            emit(f"real am{d} = {e};")
            e = f"am{d}"
        arm_c[d] = e
    SV = lambda k: P("servo", k)  # this environment's servo and battery (model.ServoParams.FIELDS)
    act_fric = [int(x) for x in ints["act_fric"]]
    if servo:
        emit("// ---- the servo in the loop: what this supply voltage and winding temperature leave of each servo")
        emit(f"real sv_vs = w.srv_v / {SV(12)};")
    emit("// ---- applied forces: joint damping, bias forces, position actuators (gain, bias terms, force range")
    emit("//      and damping are per environment)")
    for d in range(nv):
        damp = "" if live.is_zero("damping", d) else f"-{P('damping', d)} * w.qvel[{d}] "
        emit(f"real {qf(d)} = {damp}- {smooth.bias[d].code()};")
    for a in range(nu):
        gear, b0 = float(reals["act_gear"][a]), float(reals["act_bias0"][a])
        qadr, da = int(ints["act_qposadr"][a]), int(ints["act_dofadr"][a])
        g = "" if gear == 1.0 else f"{L(gear)} * "
        emit(f"{{ real c = w.ctrl[{a}];")
        if ints["act_ctrllimited"][a]:
            emit(f"  c = R_MIN(R_MAX(c, {L(reals['act_ctrlrange'][a * 2])}), {L(reals['act_ctrlrange'][a * 2 + 1])});")
        expr = f"{P('kp', a)} * c + {P('act_b1', a)} * ({g}w.qpos[{qadr}])"
        if not live.is_zero("act_b2", a):
            expr += f" + {P('act_b2', a)} * ({g}w.qvel[{da}])"
        scale = "sv_sc * " if servo else ""
        if servo:  # (the winding's temperature is read again after the solve rather than kept in a scalar until then)
            emit(f"  real sv_sc = sv_vs / (K(1) + SRV_COPPER * (w.srv_temp[{a}] - K(25)));")
            expr = f"sv_sc * ({expr})"
        if b0:
            expr += f" + {L(b0)}"
        emit(f"  real f = {expr};")
        if ints["act_forcelimited"][a]:
            emit(f"  f = R_MIN(R_MAX(f, {scale}{P('frc_range', a * 2)}), {scale}{P('frc_range', a * 2 + 1)});")
        emit(f"  w.act_force[{a}] = f; {qf(da)} += {g}f; }}")

    # ------------------------------------------------------- unconstrained acceleration
    emit("// ---- unconstrained acceleration: (P A P' + diag(armature)) qs = qf, reduced to axes")
    for i in range(nma):
        emit(f"real {F(i)} = {smooth.MA[i].code()};")
    decl("Fi", nax)
    decl("ry", nax)
    decl("qs", nv)
    block(red_diag_lines(ax, F, arm))
    block(factor_lines(nax, ax.parent, ax.madr, F, Fi))
    block(red_solve_lines(ax, F, Fi, arm, qf, qs, ry))

    def finish(lines):
        need = sorted(live.used - live.declared)
        return [f"  real s{g} = par[{g}];" for g in need] + lines

    if cut == "smooth":
        return finish(out + [f"  w.qacc[{d}] = {qs(d)};" for d in range(nv)])

    # ----------------------------------------------- rows at the two starting candidates
    emit("// ---- constraint cost at the two candidate starting points: qs and last step's solution (w.warm)")
    emit("real cost_s = K(0), cost_w = K(0);")
    fric = [(int(d), float(reals["fric_D"][i]), float(reals["fric_b"][i]), float(reals["fric_R"][i])) for i, d in enumerate(ints["fric_dof"])]
    emit("// friction rows: ffl = friction loss, frf = half-width of the quadratic zone (huge without friction loss)")
    stribeck = servo and not (live.is_zero("servo", 1) and live.is_zero("servo", 2))
    for i, (d, D, b, R) in enumerate(fric):
        fl = P("frictionloss", d)
        if servo and i in act_fric:  # gearbox friction grows with the load the servo carried at the last step
            a = act_fric.index(i)
            fl = f"{fl} + {SV(0)} * w.srv_gear[{a}]"
            if stribeck:
                fl += f" + R_EXP(-R_POW(R_ABS(w.qvel[{d}] / {SV(3)}), {SV(4)})) * ({SV(1)} + {SV(2)} * w.srv_gear[{a}])"
        emit(f"real ffl{i} = {fl}, frf{i} = ffl{i} > K(0) ? {L(R)} * ffl{i} : K(1e30);")
        emit(f"{{ real ar = -{L(b)} * w.qvel[{d}];")
        emit(f"  cost_s += fric_cost({qs(d)} - ar, ffl{i}, frf{i}, {L(D)}); cost_w += fric_cost(w.warm[{d}] - ar, ffl{i}, frf{i}, {L(D)}); }}")
    nlim = sizes["NLIM"]
    lims = [int(d) for d in ints["lim_dof"]]
    if nlim:
        emit("// joint limits: lsd = sign * D (zero while the joint is inside its range), lar = aref")
        decl("lsd", nlim, "K(0)")
        decl("lar", nlim, "K(0)")
    for n, d in enumerate(lims):
        qadr = int(ints["lim_qposadr"][n])
        solref, solimp = reals["lim_solref"][n * 2 : n * 2 + 2], reals["lim_solimp"][n * 5 : n * 5 + 5]
        k_, b_, _ = kbi(solref, solimp, 0.0, m.opt.timestep)
        emit(f"{{ real q = w.qpos[{qadr}]; real dmin = q - {P('lim_range', n * 2)}, dmax = {P('lim_range', n * 2 + 1)} - q;")
        emit(f"  real pos = R_MIN(dmin, dmax) - {L(reals['lim_margin'][n])};")
        emit("  if (pos < K(0)) {")
        emit(f"    real s = dmin < dmax ? K(1) : K(-1); real imp = {impedance(solref, solimp)};")
        emit(f"    real D = K(1) / R_MAX({L(m.dof_invweight0[d])} * (K(1) - imp) / imp, MJ_MINVAL);")
        emit(f"    real ar = -{L(b_)} * (s * w.qvel[{d}]) - {L(k_)} * imp * pos;")
        emit(f"    real xs = s * {qs(d)} - ar, xw = s * w.warm[{d}] - ar;")
        emit("    cost_s += xs < K(0) ? K(0.5) * D * xs * xs : K(0); cost_w += xw < K(0) ? K(0.5) * D * xw * xw : K(0);")
        emit(f"    lsd{n} = s * D; lar{n} = ar;")
        emit("  } }")

    for p in range(npair):
        emit(f"real mu_p{p} = {P('con', p * 4)}, ck_p{p} = {P('con', p * 4 + 1)}, cb_p{p} = {P('con', p * 4 + 2)}, cw_p{p} = {P('con', p * 4 + 3)};")
    for c in contacts:
        t, npt = c["tag"], c["n"]
        sv, ss, sw = sc(f"sv_{t}_"), sc(f"ss_{t}_"), sc(f"sw_{t}_")
        emit(f"// contacts {t}: spatial velocity and candidate accelerations of the body (difference of the two bodies for a mesh pair)")
        for nm in ("sv", "ss", "sw", "sc"):
            decl(f"{nm}_{t}_", 6, "K(0)")
        # a point's D, its kip (stiffness x impedance x depth) and its damping term are kept for the later stages
        # (not those of the terrain points: see ``groups``)
        decl(f"D_{t}_", 4, "K(0)")
        decl(f"kip_{t}_", 4, "K(0)")
        decl(f"bu_{t}_", 12, "K(0)")
        if c["mm"] is not None:
            emit(f"real fr_{t}[9];")
        act = " || ".join(f"({c['dist'](ci)} - {L(c['margin'])} < K(0))" for ci in range(4))
        if npt > 4:  # is the foot on anything that lies on the floor: the terrain loops of every stage run only then
            emit(f"int tany_{t} = " + " || ".join(f"({c['dist'](ci)} - {L(c['margin'])} < K(0))" for ci in range(4, npt)) + ";")
            act += f" || tany_{t}"
        emit(f"int any_{t} = {act};")
        emit(f"if (any_{t}) {{")
        block(s6(sv, c["sch"], lambda d: f"w.qvel[{d}]"), "    ")
        block(s6(ss, c["sch"], qs), "    ")
        block(s6(sw, c["sch"], lambda d: f"w.warm[{d}]"), "    ")
        if c["mm"] is not None:
            q_ = c["mm"]
            emit("  { // contact frame from the normal (MJX math.make_frame)")
            emit(f"    real a3[3], b3[3], c3[3]; for (int a = 0; a < 3; a++) a3[a] = w.mm_n[{q_ * 3} + a];")
            emit("    real any_a = (a3[0] != K(0) || a3[1] != K(0) || a3[2] != K(0)) ? K(1) : K(0);")
            emit("    normalize_n(a3, 3);")
            emit("    if (a3[1] > K(-0.5) && a3[1] < K(0.5)) { b3[0] = K(0); b3[1] = K(1); b3[2] = K(0); } else { b3[0] = K(0); b3[1] = K(0); b3[2] = K(1); }")
            emit("    real ab = a3[0] * b3[0] + a3[1] * b3[1] + a3[2] * b3[2];")
            emit("    for (int a = 0; a < 3; a++) b3[a] -= a3[a] * ab;")
            emit("    normalize_n(b3, 3);")
            emit("    for (int a = 0; a < 3; a++) b3[a] *= any_a;")
            emit("    cross3(c3, a3, b3);")
            emit(f"    for (int a = 0; a < 3; a++) {{ fr_{t}[a] = a3[a]; fr_{t}[3 + a] = b3[a]; fr_{t}[6 + a] = c3[a]; }} }}")
        for head, pt in groups(c):
            fr, ci = pt["frame"], pt["ci"]
            if head:
                emit("  " + head)
            emit(f"  {{ real pos = {pt['dist']} - {L(c['margin'])};")
            emit("    if (pos < K(0)) {")
            emit(f"      real imp = {c['imp']}; real D = K(1) / R_MAX({c['invw']} * (K(1) - imp) / imp, MJ_MINVAL); real kip = {c['k']} * imp * pos;")
            emit("      " + offsets(c, pt))
            pv, ps, pw = point(sv, O), point(ss, O), point(sw, O)
            emit("      " + " ".join(f"real bu{q} = {c['b']} * ({pv[q]});" for q in range(3)))
            emit("      " + " ".join(f"real zs{q} = {ps[q]} + bu{q};" for q in range(3)))
            emit("      " + " ".join(f"real zw{q} = {pw[q]} + bu{q};" for q in range(3)))
            zs, zw = ["zs0", "zs1", "zs2"], ["zw0", "zw1", "zw2"]
            emit(f"      cost_s += pyr_cost(kip + {fr.dot(0, zs)}, {fr.dot(1, zs)}, {fr.dot(2, zs)}, D);")
            emit(f"      cost_w += pyr_cost(kip + {fr.dot(0, zw)}, {fr.dot(1, zw)}, {fr.dot(2, zw)}, D);")
            if ci is not None:
                emit(f"      D_{t}_{ci} = D; kip_{t}_{ci} = kip; " + " ".join(f"bu_{t}_{ci * 3 + q} = bu{q};" for q in range(3)))
            emit("    } }")
            if head:
                emit("  }")
        emit("}")

    # ------------------------------------------------------------- pick the starting point
    emit("// ---- Gauss term of the warm start, 0.5 (M warm - qf) . (warm - qs), and the choice")
    for k in range(nax):
        emit(f"real {va(k)} = " + " + ".join(f"w.warm[{d}]" for d in ax.dofs[k]) + ";")
    decl("ta", nax)
    block(mul_lines(nax, ax.parent, ax.madr, lambda i: smooth.MA[i].code(), ta, va))
    emit("real gauss = K(0);")
    for d in range(nv):
        emit(f"real {g0(d)} = {ta(ax.of_dof[d])} + {arm(d)} * w.warm[{d}] - {qf(d)}; gauss += {g0(d)} * (w.warm[{d}] - {qs(d)});")
    emit("gauss *= K(0.5);")
    emit("int pick = (cost_w + gauss) < cost_s;   // 1: start from last step's solution")
    emit("if (!pick) gauss = K(0);")
    emit("// starting point qa, gradient gr, and dg = the diagonal of the Hessian on top of P A P'")
    for d in range(nv):
        emit(f"real {qa(d)} = pick ? w.warm[{d}] : {qs(d)}; {g0(d)} = pick ? {g0(d)} : K(0); real {gr(d)} = {g0(d)}; real {dg(d)} = {arm(d)};")

    if cut == "pick":
        return finish(out + [f"  w.qacc[{d}] = {qa(d)} + gauss * {g0(d)};" for d in range(nv)])

    # ---------------------------------------------------- gradient and Hessian at that point
    emit("// ---- gradient and Hessian at the starting point")
    for i in range(nma):
        emit(f"{F(i)} = {smooth.MA[i].code()};")
    emit("// friction rows; fa = residual (kept for the line search)")
    for i, (d, D, b, R) in enumerate(fric):
        emit(f"real fa{i} = {qa(d)} + {L(b)} * w.qvel[{d}];")
        emit(f"{{ int lo = fa{i} <= -frf{i}, hi = fa{i} >= frf{i}; {gr(d)} += lo ? -ffl{i} : (hi ? ffl{i} : {L(D)} * fa{i}); {dg(d)} += (lo || hi) ? K(0) : {L(D)}; }}")
    for n, d in enumerate(lims):
        emit(f"if (lsd{n} != K(0)) {{ real s = lsd{n} > K(0) ? K(1) : K(-1); real x = s * {qa(d)} - lar{n};")
        emit(f"  if (x < K(0)) {{ {gr(d)} += lsd{n} * x; {dg(d)} += R_ABS(lsd{n}); }} }}")

    def rows_at(c, pt, sv, with_bias):
        """The contact point's acceleration (three C expressions) for spatial vector sv."""
        t, ci = c["tag"], pt["ci"]
        lin = point(sv, O)
        bias = [f"bu_{t}_{ci * 3 + q}" if ci is not None else f"bu{q}" for q in range(3)]  # held, or the locals of ``again``
        return [f"({lin[q]} + {bias[q]})" if with_bias else f"({lin[q]})" for q in range(3)]

    def again(c, pt):
        """For a point whose D, kip and damping term are not held: C statements that work them out again
        (the same expressions as where the rows were made, so the same numbers), after its offsets o0..o2."""
        t = c["tag"]
        pv = point(sc(f"sv_{t}_"), O)
        return (f"real pos = {pt['dist']} - {L(c['margin'])}; real imp = {c['imp']}; "
                f"real D = K(1) / R_MAX({c['invw']} * (K(1) - imp) / imp, MJ_MINVAL); real kip = {c['k']} * imp * pos; "
                + " ".join(f"real bu{q} = {c['b']} * ({pv[q]});" for q in range(3)))

    for c in contacts:
        t = c["tag"]
        scv = sc(f"sc_{t}_")
        W = lambda a_, b_, t=t: f"W_{t}_{a_}{b_}"
        wr = sc(f"wr_{t}_")
        emit(f"// contacts {t}: W = sum of D g g' (upper triangle) and wr = net wrench of the active rows")
        emit("real " + ", ".join(f"{W(a_, b_)} = K(0)" for a_ in range(6) for b_ in range(a_, 6)) + ";")
        decl(f"wr_{t}_", 6, "K(0)")
        emit(f"int rows_{t} = 0;")
        emit(f"if (any_{t}) {{")
        emit("  " + " ".join(f"{scv(i)} = pick ? sw_{t}_{i} : ss_{t}_{i};" for i in range(6)))
        for head, pt in groups(c):
            fr, ci = pt["frame"], pt["ci"]
            if head:
                emit("  " + head)
            emit(f"  if ({pt['dist']} - {L(c['margin'])} < K(0)) {{")
            if ci is not None:
                emit(f"    real D = D_{t}_{ci}; real kip = kip_{t}_{ci}; " + offsets(c, pt))
            else:
                emit("    " + offsets(c, pt) + " " + again(c, pt))
            z = rows_at(c, pt, scv, True)
            emit("    " + " ".join(f"real z{q} = {z[q]};" for q in range(3)))
            zz = ["z0", "z1", "z2"]
            emit(f"    real base = kip + {fr.dot(0, zz)}, a1 = {fr.dot(1, zz)}, a2 = {fr.dot(2, zz)};")
            # wrench basis: a row's wrench is gn +- g1 or gn +- g2
            names = {}
            for i, nm in enumerate(("gn", "g1", "g2")):
                for q, e in enumerate(fr.wrench(i, O)):
                    if e is None:
                        names[(i, q)] = None
                    elif e.startswith("K(") and " " not in e:
                        names[(i, q)] = e
                    else:
                        emit(f"    real {nm}{q} = {e};")
                        names[(i, q)] = f"{nm}{q}"
            for r in range(4):
                i, sgn = 1 + r // 2, (1 if r % 2 == 0 else -1)
                x = f"base {'+' if sgn > 0 else '-'} a{i}"
                emit(f"    if ({x} < K(0)) {{")
                emit(f"      real f = -D * ({x});")
                h = []
                for q in range(6):
                    a_, b_ = names[(0, q)], names[(i, q)]
                    if a_ is None and b_ is None:
                        h.append(None)
                        continue
                    if b_ is None:
                        e = a_
                    elif a_ is None:
                        e = b_ if sgn > 0 else f"-{b_}"
                    else:
                        e = f"{a_} {'+' if sgn > 0 else '-'} {b_}"
                    emit(f"      real h{q} = {e};")
                    h.append(f"h{q}")
                emit("      " + " ".join(f"{wr(q)} += f * h{q};" for q in range(6) if h[q]))
                emit("      " + " ".join(f"real e{q} = D * h{q};" for q in range(6) if h[q]))
                emit("      " + " ".join(f"{W(a_, b_)} += e{a_} * h{b_};" for a_ in range(6) for b_ in range(a_, 6) if h[a_] and h[b_]))
                emit(f"      rows_{t}++;")
                emit("    }")
            emit("  }")
            if head:
                emit("  }")
        emit(f"  if (rows_{t}) {{")
        block(chain_add_t(c["sch"], wr, gr), "      ")
        if c["mm"] is None:
            block(chain_hess(c["chain"], W, F), "      ")
        emit("  }")
        emit("}")

    # --------------------------------------------------------------- Newton direction
    emit("// ---- Newton direction: sd = -inv(H) gr")
    block(red_diag_lines(ax, F, dg))
    block(factor_lines(nax, ax.parent, ax.madr, F, Fi))
    decl("sd", nv)
    block(red_solve_lines(ax, F, Fi, dg, gr, sd, ry))
    for c in contacts:
        if c["mm"] is None:
            continue
        t = c["tag"]
        emit("// Mesh-vs-mesh rows couple the two chains, which the tree-sparse matrix cannot hold. Their")
        emit("// Hessian term is U W U' with U the signed chain columns (nv x 6), added through the Woodbury identity:")
        emit("//   inv(H0 + U W U') x = y - Z inv(I + W U' Z) W U' y,  y = inv(H0) x,  Z = inv(H0) U")
        emit(f"if (rows_{t}) {{")
        emit("  real Fm[NMA], Fim[NAX], dgm[NV], xm[NV], Wm[36], U[NV * 6], Z[NV * 6], col[NV];")
        emit("  " + " ".join(f"Fm[{i}] = {F(i)};" for i in range(nma)))
        emit("  " + " ".join(f"Fim[{k}] = {Fi(k)};" for k in range(nax)))
        emit("  " + " ".join(f"dgm[{d}] = {dg(d)}; xm[{d}] = {sd(d)};" for d in range(nv)))
        emit("  " + " ".join(f"Wm[{a_ * 6 + b_}] = W_{t}_{min(a_, b_)}{max(a_, b_)};" for a_ in range(6) for b_ in range(6)))
        emit("  for (int i = 0; i < NV * 6; i++) U[i] = K(0);")
        for k, sg in c["sch"]:
            for d in ax.dofs[k]:
                for q in range(6):
                    v = smooth.cdofA[k][q]
                    if v.is_const and v.c == 0:
                        continue
                    val = L(sg * v.c) if v.is_const else ("" if sg > 0 else "-") + v.s
                    emit(f"  U[{d * 6 + q}] = {val};")
        emit("  for (int a = 0; a < 6; a++) {")
        emit("    for (int d = 0; d < NV; d++) col[d] = U[d * 6 + a];")
        emit("    red_solve(Fm, Fim, dgm, col, col);")
        emit("    for (int d = 0; d < NV; d++) Z[d * 6 + a] = col[d];")
        emit("  }")
        emit("  woodbury6(U, Z, Wm, xm);")
        emit("  " + " ".join(f"{sd(d)} = xm[{d}];" for d in range(nv)))
        emit("}")
    emit("real snorm = K(0);")
    for d in range(nv):
        emit(f"{sd(d)} = -{sd(d)}; snorm += {sd(d)} * {sd(d)};")
    emit("snorm = R_SQRT(snorm);")

    if cut == "newton":
        return finish(out + [f"  w.qacc[{d}] = {qa(d)} + snorm * {sd(d)};" for d in range(nv)])

    # -------------------------------------------------------------------- line search
    emit("// ---- line search: the smooth part of the cost along the direction, then the rows that can act")
    emit("real gtol = opt_tolerance * opt_ls_tolerance * snorm * stat_meaninertia * K(NV);")
    for k in range(nax):
        emit(f"{va(k)} = " + " + ".join(sd(d) for d in ax.dofs[k]) + ";")
    block(mul_lines(nax, ax.parent, ax.madr, lambda i: smooth.MA[i].code(), ta, va))
    emit("real qg1 = K(0), qg2 = K(0);")
    for d in range(nv):
        emit(f"qg1 += {sd(d)} * {g0(d)}; qg2 += {arm(d)} * {sd(d)} * {sd(d)};")
    emit("qg2 += " + " + ".join(f"{va(k)} * {ta(k)}" for k in range(nax)) + ";")
    emit("qg2 *= K(0.5);")
    # The cost along the direction is the smooth quadratic plus, per row with residual x = a + alpha v:
    #   friction row: linear outside [-frf, frf] (slope +-ffl), 0.5 D x^2 inside
    #   live row (violated limit, penetrating contact's row): 0.5 D x^2 while x < 0
    # Live rows are kept scaled by sqrt(D / 2), so a row is two numbers and its cost is x^2.
    for i, (d, D, b, R) in enumerate(fric):
        emit(f"real fh{i} = -K(0.5) * frf{i} * ffl{i}, ffv{i} = ffl{i} * {sd(d)}, fDv{i} = {L(D)} * {sd(d)}, fDvv{i} = fDv{i} * {sd(d)};")
    emit("real LA[NLIVE], LV[NLIVE]; int nl = 0;")
    push = "LA[nl] = rs * ({a}); LV[nl] = rs * ({v}); nl++;"
    for n, d in enumerate(lims):
        emit(f"if (lsd{n} != K(0)) {{ real s = lsd{n} > K(0) ? K(1) : K(-1); real rs = R_SQRT(K(0.5) * R_ABS(lsd{n}));")
        emit("  " + push.format(a=f"s * {qa(d)} - lar{n}", v=f"s * {sd(d)}") + " }")
    for c in contacts:
        t = c["tag"]
        scv, srv = sc(f"sc_{t}_"), sc("sr")
        emit(f"if (any_{t}) {{")
        decl("sr", 6)
        out[-1] = "  " + out[-1]
        block(s6(srv, c["sch"], sd), "    ")
        for head, pt in groups(c):
            fr, ci = pt["frame"], pt["ci"]
            if head:
                emit("  " + head)
            emit(f"  if ({pt['dist']} - {L(c['margin'])} < K(0)) {{")
            if ci is not None:
                emit(f"    real D = D_{t}_{ci}; real kip = kip_{t}_{ci}; " + offsets(c, pt))
            else:
                emit("    " + offsets(c, pt) + " " + again(c, pt))
            emit("    real rs = R_SQRT(K(0.5) * D);")
            z, u = rows_at(c, pt, scv, True), rows_at(c, pt, srv, False)
            emit("    " + " ".join(f"real z{q} = {z[q]};" for q in range(3)) + " " + " ".join(f"real u{q} = {u[q]};" for q in range(3)))
            zz, uu = ["z0", "z1", "z2"], ["u0", "u1", "u2"]
            emit(f"    real base = kip + {fr.dot(0, zz)}, a1 = {fr.dot(1, zz)}, a2 = {fr.dot(2, zz)};")
            emit(f"    real vb = {fr.dot(0, uu)}, v1 = {fr.dot(1, uu)}, v2 = {fr.dot(2, uu)};")
            for r in range(4):
                i, sg = 1 + r // 2, ("+" if r % 2 == 0 else "-")
                emit("    " + push.format(a=f"base {sg} a{i}", v=f"vb {sg} v{i}"))
            emit("  }")
            if head:
                emit("  }")
        emit("}")

    def ls_eval(alphas, tags, indent):
        """Cost (lc), slope (ld) and curvature (le) along the direction at each alpha, in one pass over the rows."""
        for al, t in zip(alphas, tags):
            emit(f"real lc{t} = gauss + {al} * (qg1 + {al} * qg2), ld{t} = qg1 + K(2) * {al} * qg2, le{t} = K(2) * qg2;", indent)
        for i, (d, D, b, R) in enumerate(fric):
            for al, t in zip(alphas, tags):
                emit(f"{{ real x = fa{i} + {al} * {sd(d)}; int lo = x <= -frf{i}, hi = x >= frf{i}; real fx = ffl{i} * x;", indent)
                emit(f"  lc{t} += lo ? fh{i} - fx : (hi ? fh{i} + fx : {L(0.5 * D)} * x * x); ld{t} += lo ? -ffv{i} : (hi ? ffv{i} : fDv{i} * x); "
                     f"le{t} += (lo || hi) ? K(0) : fDvv{i}; }}", indent)
        emit("for (int i = 0; i < nl; i++) {", indent)
        emit("  real a = LA[i], v = LV[i], vv = K(2) * v * v;", indent)
        for al, t in zip(alphas, tags):
            emit(f"  {{ real x = a + {al} * v, mn = R_MIN(x, K(0)); lc{t} += mn * mn; ld{t} += K(2) * mn * v; le{t} += x < K(0) ? vv : K(0); }}", indent)
        emit("}", indent)

    emit("// MJX's exact line search (solver._linesearch): bracket the minimum, then up to OPT_LS_ITERATIONS refinements")
    emit("LSPoint p0, lo, hi;")
    emit("{")
    ls_eval(["K(0)"], ["a"], "    ")
    emit("  p0 = ls_pt(K(0), lca, lda, lea); }")
    emit("{ real al = p0.alpha - p0.d0 / p0.d1;")
    ls_eval(["al"], ["b"], "    ")
    emit("  lo = ls_pt(al, lcb, ldb, leb); }")
    emit("if (lo.d0 < p0.d0) { hi = p0; } else { hi = lo; lo = p0; }")
    emit("int swap = 1;")
    emit("for (int it = 0; it < OPT_LS_ITERATIONS; it++) {")
    emit("  int done = !swap || ((lo.d0 < K(0)) && (lo.d0 > -gtol)) || ((hi.d0 > K(0)) && (hi.d0 < gtol));")
    emit("  if (done) break;")
    emit("  real al0 = lo.alpha - lo.d0 / lo.d1, al1 = hi.alpha - hi.d0 / hi.d1, al2 = K(0.5) * (lo.alpha + hi.alpha);")
    ls_eval(["al0", "al1", "al2"], ["0", "1", "2"], "    ")
    emit("  LSPoint lo_next = ls_pt(al0, lc0, ld0, le0), hi_next = ls_pt(al1, lc1, ld1, le1), mid = ls_pt(al2, lc2, ld2, le2);")
    emit("  int s1 = in_bracket(lo.d0, lo_next.d0); if (s1) lo = lo_next;")
    emit("  int s2 = in_bracket(lo.d0, mid.d0); if (s2) lo = mid;")
    emit("  int s3 = in_bracket(lo.d0, hi_next.d0); if (s3) lo = hi_next;")
    emit("  int s4 = in_bracket(hi.d0, hi_next.d0); if (s4) hi = hi_next;")
    emit("  int s5 = in_bracket(hi.d0, mid.d0); if (s5) hi = mid;")
    emit("  int s6 = in_bracket(hi.d0, lo_next.d0); if (s6) hi = lo_next;")
    emit("  swap = s1 || s2 || s3 || s4 || s5 || s6;")
    emit("}")
    emit("real alpha = ((lo.cost < p0.cost) || (hi.cost < p0.cost)) ? (lo.cost < hi.cost ? lo.alpha : hi.alpha) : K(0);")
    for d in range(nv):
        emit(f"w.qacc[{d}] = {qa(d)} + alpha * {sd(d)};")
    if servo:
        emit("// ---- the servo in the loop: the load through each gearbox, each winding's current and heat, the supply")
        emit("// (M qacc on a dof is g0 + qf + alpha M sd; its friction row's force follows from the row's residual)")
        emit("{ real sv_watts = K(0), sv_heat = K(0), sv_v = w.srv_v;")
        for a in range(nu):
            d, i = int(ints["act_dofadr"][a]), act_fric[a]
            k = ax.of_dof[d]
            emit(f"  {{ real Mq = {g0(d)} + {qf(d)} + alpha * ({ta(k)} + {arm(d)} * {sd(d)});")
            if i >= 0:
                D = fric[i][1]
                emit(f"    real x = fa{i} + alpha * {sd(d)}, ff = x <= -frf{i} ? ffl{i} : (x >= frf{i} ? -ffl{i} : -{L(D)} * x);")
            else:
                emit("    real ff = K(0);")
            damp = "K(0)" if live.is_zero("damping", d) else f"{P('damping', d)} * w.qvel[{d}]"
            gear = float(reals["act_gear"][a])
            emit(f"    real motor = {'' if gear == 1.0 else L(gear) + ' * '}w.act_force[{a}] - {damp};")
            emit(f"    w.srv_gear[{a}] = R_ABS(Mq - ff - K(2) * motor);")
            emit(f"    real T = w.srv_temp[{a}], r = {SV(6)} * (K(1) + SRV_COPPER * (T - K(25)));")
            emit(f"    real amps = R_MIN(R_ABS(motor) / {SV(5)}, sv_v / r), h = amps * amps * r;")
            emit(f"    sv_watts += h + R_MAX(motor * w.qvel[{d}], K(0)); sv_heat += h;")
            emit(f"    w.srv_temp[{a}] = T + opt_timestep * (h - (T - {SV(10)}) / {SV(8)}) / {SV(9)}; }}")
        emit(f"  sv_watts += {SV(11)};")
        emit(f"  w.srv_v = R_MAX(ocv_volts(w.srv_soc0 - w.srv_joules / (K(3600) * {SV(13)})) - sv_watts / R_MAX(sv_v, K(1)) * {SV(7)}, K(0));")
        emit("  w.srv_joules += sv_watts * opt_timestep; w.srv_heat += sv_heat * opt_timestep; }")
    emit("#ifdef MM_KEEP_DEBUG")
    for d in range(nv):
        emit(f"w.qfrc_smooth[{d}] = {qf(d)}; w.qacc_smooth[{d}] = {qs(d)}; w.grad[{d}] = {gr(d)}; w.search[{d}] = {sd(d)};")
    emit("#endif")
    return finish(out)
