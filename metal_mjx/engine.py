"""Batched physics on the Apple GPU: one Metal thread per environment.

    engine = MetalEngine(mj_model, n_env=8192, nsub=10)
    engine.qpos[:], engine.qvel[:] = ...      # numpy views of GPU memory
    engine.ctrl[:] = ...
    engine.step()                             # nsub physics steps for every environment
    engine.sensordata                         # from the last substep, MuJoCo's sensor layout

State, controls, per-environment model parameters and sensor outputs live in
shared (unified-memory) Metal buffers, exposed as live numpy arrays.

Per-environment parameters. ``MetalEngine(model, n)`` builds a kernel that takes any
parameters: ``engine.params`` is the buffer of full parameter rows (model.param_values).
``MetalEngine(model, n, models=[...])`` (or ``params=``) builds the kernel for that batch of
environments: what is the same in all of them is compiled in, what varies together shares a
scalar (gen.Live), and the step is faster for it. ``set_models`` / ``set_params`` then accept
only parameters of that shape.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import model as M
from .gpu import GPU

_WRAPPER = r"""
#include <metal_stdlib>
using namespace metal;
typedef float real;
#define CARR_I constant int
#define CARR_R constant float
%(PRELUDE)s
%(CORE)s

kernel void mm_step(device const float* params [[buffer(0)]],
                    device float* qpos [[buffer(1)]],
                    device float* qvel [[buffer(2)]],
                    device const float* ctrl [[buffer(3)]],
                    device float* warm [[buffer(4)]],
                    device float* sens [[buffer(5)]],
                    device float* servo [[buffer(6)]],
#if NTC > 0
                    device const float* ter [[buffer(7)]],
                    device const float* tenvs [[buffer(8)]],
#endif
                    uint env [[thread_position_in_grid]]) {
  Work w;
  device const float* p = params + env * NPARAM;
#if NTC > 0
  device const float* tenv = tenvs + env * TER_NROW;  // what lies on this environment's floor (model.py Terrain)
#else
  device const float* ter = p; device const float* tenv = p;  // a flat floor: never read
#endif
#ifdef SERVO
  device float* sv = servo + env * (4 + 2 * NU);
  w.srv_v = sv[0]; w.srv_soc0 = sv[1]; w.srv_joules = sv[2]; w.srv_heat = sv[3];
  for (int i = 0; i < NU; i++) { w.srv_temp[i] = sv[4 + i]; w.srv_gear[i] = sv[4 + NU + i]; }
#endif
  for (int i = 0; i < NQ; i++) w.qpos[i] = qpos[env * NQ + i];
  for (int i = 0; i < NV; i++) { w.qvel[i] = qvel[env * NV + i]; w.warm[i] = warm[env * NV + i]; }
  for (int i = 0; i < NU; i++) w.ctrl[i] = ctrl[env * NU + i];
  real s[NSENS];
  for (int i = 0; i < NSENS; i++) s[i] = 0;
  for (int i = 0; i < NSUB; i++) physics_step(w, p, ter, tenv, s, i == NSUB - 1);
  for (int i = 0; i < NQ; i++) qpos[env * NQ + i] = w.qpos[i];
  for (int i = 0; i < NV; i++) { qvel[env * NV + i] = w.qvel[i]; warm[env * NV + i] = w.warm[i]; }
  for (int i = 0; i < NSENS; i++) sens[env * NSENS + i] = s[i];
#ifdef SERVO
  sv[0] = w.srv_v; sv[2] = w.srv_joules; sv[3] = w.srv_heat;
  for (int i = 0; i < NU; i++) { sv[4 + i] = w.srv_temp[i]; sv[4 + NU + i] = w.srv_gear[i]; }
#endif
}
"""


class MetalEngine:
    def __init__(self, model: mujoco.MjModel, n_env: int, nsub: int = 1, fast_math: bool = False, gpu: GPU | None = None,
                 models: list[mujoco.MjModel] | None = None, params: np.ndarray | None = None, servo: bool = False,
                 patch: float = M.MJX_PATCH, terrain=None):
        """``servo``: run the servo model in the step (model.ServoParams); its state is ``engine.servo``
        (model.servo_state_size: volts, state of charge, joules, heat, temperatures, gearbox loads).
        ``terrain``: what lies on the floor (terrain.Terrain, one row of heights per environment)."""
        if models is not None:
            base = M.export(model, terrain=terrain)
            params = np.stack([M.pack_params(base, m) for m in models])
        self.spec = M.export(model, params, servo=servo, patch=patch, terrain=terrain)
        self.general = params is None
        self.n = n_env
        self.nsub = nsub
        self.gpu = gpu or GPU()
        src = _WRAPPER % dict(PRELUDE=M.prelude(self.spec, {"NSUB": nsub}), CORE=M.core_source(self.spec))
        self.source = src
        self.kernel = self.gpu.kernel(src, "mm_step", fast_math=fast_math)
        s = self.spec
        self._params = self.gpu.buffer((n_env, s.nlive))
        self._qpos = self.gpu.buffer((n_env, s.nq))
        self._qvel = self.gpu.buffer((n_env, s.nv))
        self._ctrl = self.gpu.buffer((n_env, s.nu))
        self._warm = self.gpu.buffer((n_env, s.nv))
        self._sens = self.gpu.buffer((n_env, s.nsens))
        self._servo = self.gpu.buffer((n_env, s.nservo))
        self.servo = self._servo.np
        self.servo[:] = M.servo_initial_state(s.nu)
        self._buffers = [self._params, self._qpos, self._qvel, self._ctrl, self._warm, self._sens, self._servo]
        if terrain is not None:
            assert terrain.n_env == n_env, "the terrain has a row of heights per environment"
            self._ter, self._tenv = self.gpu.buffer(terrain.shared.shape), self.gpu.buffer(terrain.rows.shape)
            self._ter.np[:], self._tenv.np[:] = terrain.shared, terrain.rows
            self._buffers += [self._ter, self._tenv]
        self.live, self.qpos, self.qvel = self._params.np, self._qpos.np, self._qvel.np
        self.ctrl, self.warm, self.sensordata = self._ctrl.np, self._warm.np, self._sens.np
        # the full parameter rows, writable in place, when the kernel takes any parameters
        self.params = self.live if self.general else None
        self.set_params(np.tile(s.default_params, (n_env, 1)) if params is None else params)
        self.qpos[:] = model.qpos0.astype(np.float32)

    def set_params(self, params: np.ndarray) -> None:
        """Full parameter rows (model.param_values), one per environment. A kernel built for a batch
        raises ValueError for parameters that do not have that batch's shape."""
        self.live[:] = self.spec.live_rows(np.asarray(params, dtype=np.float64))

    def set_models(self, models: list[mujoco.MjModel]) -> None:
        """Per-environment model parameters from (randomized) copies of the model."""
        self.set_params(np.stack([M.pack_params(self.spec, m) for m in models]))

    def step(self) -> None:
        """Advance every environment by ``nsub`` physics steps and wait for the GPU."""
        self.kernel.run(self._buffers, self.n)
