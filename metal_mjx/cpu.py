"""CPU build of the physics core (clang++), for testing against MuJoCo.

The same ``core.h`` that runs on the GPU is compiled here as ordinary C++,
in float or double, and called one environment at a time through ctypes.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import model as M

_WRAPPER = r"""
#include <cmath>
typedef %(REAL)s real;
#define MM_KEEP_DEBUG 1   // the generated step also stores its intermediate results
#define CARR_I static const int
#define CARR_R static const real
%(PRELUDE)s
%(CORE)s

// servo state (model.py servo_state_size): volts, state of charge, joules, heat, temperatures, gearbox loads
#define NSERVO (4 + 2 * NU)
static void load_servo(Work& w, const real* s) {
  w.srv_v = s[0]; w.srv_soc0 = s[1]; w.srv_joules = s[2]; w.srv_heat = s[3];
  for (int a = 0; a < NU; a++) { w.srv_temp[a] = s[4 + a]; w.srv_gear[a] = s[4 + NU + a]; }
}
static void store_servo(const Work& w, real* s) {
  s[0] = w.srv_v; s[1] = w.srv_soc0; s[2] = w.srv_joules; s[3] = w.srv_heat;
  for (int a = 0; a < NU; a++) { s[4 + a] = w.srv_temp[a]; s[4 + NU + a] = w.srv_gear[a]; }
}

static void load(Work& w, const real* qpos, const real* qvel, const real* ctrl, const real* warm) {
  for (int i = 0; i < NQ; i++) w.qpos[i] = qpos[i];
  for (int i = 0; i < NV; i++) { w.qvel[i] = qvel[i]; w.warm[i] = warm[i]; }
  for (int i = 0; i < NU; i++) w.ctrl[i] = ctrl[i];
}

extern "C" {

// Advance one environment by nsub physics steps; sensors come from the last one.
// params: the row this build's step reads (live scalars for the generated step, the full row for the reference loops).
// servo: the servo model's state, advanced in place (ignored by a build without it).
// ter, tenv: what lies on the floor and this environment's row of it (model.py Terrain; unused when NTC is 0).
void mm_step(const real* params, real* qpos, real* qvel, const real* ctrl, real* warm, real* sens, int nsub, real* servo,
             const real* ter, const real* tenv) {
  Work w;
  load(w, qpos, qvel, ctrl, warm);
  load_servo(w, servo);
  for (int i = 0; i < nsub; i++) physics_step(w, params, ter, tenv, sens, i == nsub - 1);
  store_servo(w, servo);
  for (int i = 0; i < NQ; i++) qpos[i] = w.qpos[i];
  for (int i = 0; i < NV; i++) { qvel[i] = w.qvel[i]; warm[i] = w.warm[i]; }
}

// One forward pass of the reference loops (no integration); copies intermediate quantities to `out`.
// params: the full parameter row.
void mm_debug(const real* params, const real* qpos, const real* qvel, const real* ctrl, const real* warm, real* sens, real* out,
              const real* ter, const real* tenv) {
  Work w;
  load(w, qpos, qvel, ctrl, warm);
  fwd_position(w, params);
  collide(w, ter, tenv);
  make_constraint(w, params);
  fwd_velocity(w, params);
  fwd_acceleration(w, params);
  solve(w);
#ifdef MM_GENERATED
  // this build's sensors read the per-axis layout
  for (int d = 0; d < NV; d++)
    for (int k = 0; k < 6; k++) { w.cdofA[dof_axis[d] * 6 + k] = w.cdof[d * 6 + k]; w.cdof_dotA[dof_axis[d] * 6 + k] = w.cdof_dot[d * 6 + k]; }
#endif
  sensors(w, sens);
  int o = 0;
%(DEBUG_COPY)s
  // dense inertia matrix
  for (int i = 0; i < NV * NV; i++) out[o + i] = 0;
  for (int i = 0; i < NV; i++) {
    int a = dof_Madr[i];
    int j = i;
    while (j >= 0) { out[o + i * NV + j] = w.M[a]; out[o + j * NV + i] = w.M[a]; a++; j = dof_parentid[j]; }
  }
  o += NV * NV;
  // constraint rows in MJX's layout: friction loss, joint limits, contacts (zero where a row cannot act)
  const int nsingle = NFRIC + NLIM, nefc = NFRIC + NLIM + NCROW;
  real* D = out + o; real* aref = D + nefc; real* es = aref + nefc; real* J = es + nsingle;
  for (int i = 0; i < 2 * nefc + nsingle + NCROW * NV; i++) D[i] = 0;
  for (int i = 0; i < NFRIC; i++) { D[i] = fric_D[i]; aref[i] = w.fr_aref[i]; es[i] = 1; }
  for (int n = 0; n < NLIM; n++) {
    int e = NFRIC + n;
    D[e] = w.la_D[n]; aref[e] = w.la_aref[n]; es[e] = w.la_s[n];
  }
  for (int c2 = 0; c2 < NCON; c2++) {
    if (!w.con_act[c2]) continue;
    int p = c2 / NPC;
    for (int rr = 0; rr < 4; rr++) {
      int r = c2 * 4 + rr;
      D[nsingle + r] = w.con_D[c2]; aref[nsingle + r] = w.con_aref[r];
      for (int a = 0; a < chain_len[pair_chain[p]]; a++) {
        int d = chain_dofs[pair_chain[p] * MAXCHAIN + a];
        real s = 0;
        for (int q = 0; q < 6; q++) s += w.con_g[r * 6 + q] * w.cdof[d * 6 + q];
        J[r * NV + d] = s;
      }
    }
  }
}

int mm_work_bytes() { return (int)sizeof(Work); }

// Generated code against the reference loops on the same state.
// params: the full parameter row (reference loops); live: the generated step's row for the same environment.
// out = the fields listed in CPUCore.pair, reference first, then generated. Returns 0 if this build has no generated code.
int mm_pair(const real* params, const real* live, const real* qpos, const real* qvel, const real* ctrl, const real* warm,
            const real* servo, real* out, const real* ter, const real* tenv) {
#ifdef MM_GENERATED
  for (int pass = 0; pass < 2; pass++) {
    Work w;
    for (int i = 0; i < NBODY * 6; i++) w.cvel[i] = 0;
    for (int i = 0; i < NBODY * 3; i++) w.subtree_com[i] = 0;
    load(w, qpos, qvel, ctrl, warm);
    load_servo(w, servo);
    real* M = out + NBODY * 10 + NV * 6;
    for (int i = 0; i < NV * NV; i++) M[i] = 0;
    if (pass == 0) {
      fwd_position(w, params); fwd_velocity(w, params); collide(w, ter, tenv);
#if NMM > 0
      collide_mm(w);
#endif
      make_constraint(w, params);
#ifdef SERVO
      servo_pre(w, params);
#endif
      fwd_acceleration(w, params); solve(w);
#ifdef SERVO
      servo_post(w, params);
#endif
      for (int i = 0; i < NV; i++) {
        int a = dof_Madr[i], j = i;
        while (j >= 0) { M[i * NV + j] = w.M[a]; M[j * NV + i] = w.M[a]; a++; j = dof_parentid[j]; }
      }
    } else {
      gen_step(w, live, ter, tenv, 1);
      for (int d = 0; d < NV; d++)
        for (int k = 0; k < 6; k++) { w.cdof[d * 6 + k] = w.cdofA[dof_axis[d] * 6 + k]; w.cdof_dot[d * 6 + k] = w.cdof_dotA[dof_axis[d] * 6 + k]; }
      for (int k = 0; k < NAX; k++) {
        int a = ax_Madr[k], l = k;
        while (l >= 0) {
          for (int i = 0; i < ax_ndof[k]; i++)
            for (int j = 0; j < ax_ndof[l]; j++) { int di = ax_dof0[k] + i, dj = ax_dof0[l] + j; M[di * NV + dj] = w.MA[a]; M[dj * NV + di] = w.MA[a]; }
          a++; l = ax_parent[l];
        }
      }
      for (int d = 0; d < NV; d++) M[d * NV + d] += params[P_ARMATURE + d];
    }
    for (int i = 0; i < NBODY * 3; i++) *out++ = w.xpos[i];
    for (int i = 0; i < NBODY * 4; i++) *out++ = w.xquat[i];
    for (int i = 0; i < NBODY; i++) for (int k = 0; k < 3; k++) *out++ = w.subtree_com[body_rootid[i] * 3 + k];
    for (int i = 0; i < NV * 6; i++) *out++ = w.cdof[i];
    out += NV * NV;
    for (int i = 0; i < NBODY * 6; i++) *out++ = w.cvel[i];
    for (int i = 0; i < NV * 6; i++) *out++ = w.cdof_dot[i];
    for (int i = 0; i < NV; i++) *out++ = w.qfrc_bias[i];
    for (int i = 0; i < NQ; i++) *out++ = w.qpos[i];
    for (int i = 0; i < NV; i++) *out++ = w.qfrc_smooth[i];
    for (int i = 0; i < NV; i++) *out++ = w.qacc_smooth[i];
    for (int i = 0; i < NV; i++) *out++ = w.grad[i];
    for (int i = 0; i < NV; i++) *out++ = w.search[i];
    for (int i = 0; i < NV; i++) *out++ = w.qacc[i];
    for (int i = 0; i < NU; i++) *out++ = w.act_force[i];
    store_servo(w, out); out += NSERVO;
  }
  return 1;
#else
  return 0;
#endif
}

// Mesh-vs-mesh collision alone: hull 0 at (posa, mata) against hull 0 at (posb, matb).
// out = dist[4], pos[12], normal[3]. Returns 0 if the model has no such pair.
int mm_test_convex(const real* posa, const real* mata, const real* posb, const real* matb, real* out) {
#if NMM > 0
  real pa[3], ma[9], pb[3], mb[9], dist[4], pos[12], nrm[3];
  for (int i = 0; i < 3; i++) { pa[i] = posa[i]; pb[i] = posb[i]; }
  for (int i = 0; i < 9; i++) { ma[i] = mata[i]; mb[i] = matb[i]; }
  convex_convex(0, 0, pa, ma, pb, mb, dist, pos, nrm);
  for (int i = 0; i < 4; i++) out[i] = dist[i];
  for (int i = 0; i < 12; i++) out[4 + i] = pos[i];
  for (int i = 0; i < 3; i++) out[16 + i] = nrm[i];
  return 1;
#else
  return 0;
#endif
}

}
"""


class CPUCore:
    def __init__(self, spec: M.ModelSpec, double: bool = True, opt: str = "-O2", generated: bool = True):
        self.spec = spec
        self.generated = generated
        self.dtype = np.float64 if double else np.float32
        self.fields = M.debug_fields(spec)
        copy = "\n".join(f"  for (int i = 0; i < {n}; i++) out[o++] = w.{name}[i];" for name, n in self.fields)
        src = _WRAPPER % dict(
            REAL="double" if double else "float", PRELUDE=M.prelude(spec), CORE=M.core_source(spec, generated), DEBUG_COPY=copy
        )
        key = hashlib.sha1((src + opt).encode()).hexdigest()[:16]
        build = Path(tempfile.gettempdir()) / "metal_mjx_build"
        build.mkdir(exist_ok=True)
        cpp, lib = build / f"core_{key}.cpp", build / f"core_{key}.dylib"
        if not lib.exists():
            cpp.write_text(src)
            cmd = ["xcrun", "clang++", "-std=c++17", opt, "-shared", "-fPIC", "-o", str(lib), str(cpp)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"clang++ failed:\n{res.stderr[:4000]}")
        self.lib = ctypes.CDLL(str(lib))
        self.work_bytes = self.lib.mm_work_bytes()

    def _terrain(self, tenv):
        """Pointers to what lies on the floor (the spec's shared data) and one environment's row of it."""
        t = self.spec.terrain
        if t is None:
            self._ter_keep = (self._arr(np.zeros(4)), self._arr(np.zeros(4)))
        else:
            self._ter_keep = (self._arr(t.shared), self._arr(t.rows[0] if tenv is None else tenv))
        return self._p(self._ter_keep[0]), self._p(self._ter_keep[1])

    def pair(self, params, qpos, qvel, ctrl=None, warm=None, servo=None, tenv=None):
        """One forward pass by the reference loops and by the generated code: (reference, generated),
        each a dict of stage outputs (the generated ones expanded from axes to dofs). ``servo``: the servo
        model's state before the pass; each side's "servo" output is its state after. ``tenv``: this
        environment's terrain row (model.Terrain.rows), for a spec exported with terrain."""
        s = self.spec.sizes
        nb, nv = s["NBODY"], s["NV"]
        fields = [("xpos", nb * 3), ("xquat", nb * 4), ("root_com", nb * 3), ("cdof", nv * 6), ("M", nv * nv),
                  ("cvel", nb * 6), ("cdof_dot", nv * 6), ("qfrc_bias", nv), ("qpos", s["NQ"]),
                  ("qfrc_smooth", nv), ("qacc_smooth", nv), ("grad", nv), ("search", nv), ("qacc", nv),
                  ("act_force", s["NU"]), ("servo", self.spec.nservo)]
        total = sum(n for _, n in fields)
        out = np.zeros(2 * total, dtype=self.dtype)
        ctrl = np.zeros(s["NU"]) if ctrl is None else ctrl
        warm = np.zeros(nv) if warm is None else warm
        params, qpos, qvel, ctrl, warm = (self._arr(np.array(x)) for x in (params, qpos, qvel, ctrl, warm))
        live = self._arr(self.spec.live_rows(params))
        servo = self._arr(M.servo_initial_state(s["NU"]) if servo is None else servo)
        if not self.lib.mm_pair(self._p(params), self._p(live), self._p(qpos), self._p(qvel), self._p(ctrl), self._p(warm), self._p(servo),
                                self._p(out), *self._terrain(tenv)):
            raise RuntimeError("this build has no generated code")
        res = []
        for half in (out[:total], out[total:]):
            d, o = {}, 0
            for name, n in fields:
                d[name] = half[o : o + n]
                o += n
            res.append(d)
        return res[0], res[1]

    def _p(self, a: np.ndarray):
        return a.ctypes.data_as(ctypes.c_void_p)

    def _arr(self, x) -> np.ndarray:
        return np.ascontiguousarray(x, dtype=self.dtype)

    def step(self, params, qpos, qvel, ctrl, warm, nsub: int = 1, servo=None, tenv=None):
        """Returns (qpos, qvel, warm, sensordata) after ``nsub`` physics steps. ``params``: the full parameter row.
        ``servo``: the servo model's state (model.servo_initial_state), advanced in place if it is a float array
        of this core's precision."""
        params, qpos, qvel, ctrl, warm = (self._arr(np.array(x)) for x in (params, qpos, qvel, ctrl, warm))
        if self.generated:
            params = self._arr(self.spec.live_rows(params))
        sens = np.zeros(self.spec.nsens, dtype=self.dtype)
        servo = self._arr(M.servo_initial_state(self.spec.nu)) if servo is None else servo
        assert servo.dtype == self.dtype and servo.flags.c_contiguous
        self.lib.mm_step(self._p(params), self._p(qpos), self._p(qvel), self._p(ctrl), self._p(warm), self._p(sens), ctypes.c_int(nsub),
                         self._p(servo), *self._terrain(tenv))
        return qpos, qvel, warm, sens

    def convex(self, posa, mata, posb, matb):
        """Mesh-vs-mesh collision of the model's first convex hull with itself: (dist[4], pos[4, 3], normal[3])."""
        posa, mata, posb, matb = (self._arr(x).reshape(-1) for x in (posa, mata, posb, matb))
        out = np.zeros(19, dtype=self.dtype)
        if not self.lib.mm_test_convex(self._p(posa), self._p(mata), self._p(posb), self._p(matb), self._p(out)):
            raise RuntimeError("the model has no mesh-vs-mesh pair")
        return out[:4].copy(), out[4:16].reshape(4, 3).copy(), out[16:].copy()

    def debug(self, params, qpos, qvel, ctrl, warm, tenv=None) -> dict[str, np.ndarray]:
        """Intermediate quantities of one forward pass."""
        params, qpos, qvel, ctrl, warm = (self._arr(x) for x in (params, qpos, qvel, ctrl, warm))
        sens = np.zeros(self.spec.nsens, dtype=self.dtype)
        s = self.spec.sizes
        nsingle = s["NFRIC"] + s["NLIM"]
        ncrow = s["NPAIR"] * (4 + s["NTC"]) * 4
        nefc = nsingle + ncrow
        extra = [("M", s["NV"] * s["NV"]), ("efc_D", nefc), ("efc_aref", nefc), ("efc_s", nsingle), ("Jc", ncrow * s["NV"])]
        out = np.zeros(sum(n for _, n in self.fields + extra), dtype=self.dtype)
        self.lib.mm_debug(self._p(params), self._p(qpos), self._p(qvel), self._p(ctrl), self._p(warm), self._p(sens), self._p(out),
                          *self._terrain(tenv))
        res, o = {"sensordata": sens}, 0
        for name, n in self.fields + extra:
            res[name] = out[o : o + n].copy()
            o += n
        return res
