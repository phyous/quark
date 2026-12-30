"""Batched numpy port of upstream ``PolyReferenceMotion``.

Upstream stores one degree-15 polynomial per reference-motion dimension (40 of
them) for each (dx, dy, dtheta) gait on a regular grid, and evaluates the gait
nearest to the commanded velocity at phase ``i / nb_steps_in_period``.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from .model import UPSTREAM

PKL = UPSTREAM / "data" / "polynomial_coefficients.pkl"


class PolyReferenceMotion:
    def __init__(self, pkl_path: Path = PKL):
        npz_path = Path(pkl_path).with_suffix(".duck_trainer.npz")
        if not npz_path.exists():
            self._convert(Path(pkl_path), npz_path)
        z = np.load(npz_path)
        self.dxs, self.dys, self.dthetas = z["dxs"], z["dys"], z["dthetas"]
        self.data = z["data"]  # (nx, ny, nth, ndim, ncoef), highest power first
        self.period = float(z["period"])
        self.fps = int(z["fps"])
        self.nb_steps_in_period = int(self.period * self.fps)
        # Upstream initialises each range to [0, 0] and widens it.
        self.dx_range = (min(0.0, self.dxs.min()), max(0.0, self.dxs.max()))
        self.dy_range = (min(0.0, self.dys.min()), max(0.0, self.dys.max()))
        self.dtheta_range = (min(0.0, self.dthetas.min()), max(0.0, self.dthetas.max()))
        self.ndim = self.data.shape[3]
        # The phase only takes nb_steps_in_period values, so every gait is
        # evaluated once up front: table[ix, iy, itheta, phase] -> frame.
        t = np.clip(np.arange(self.nb_steps_in_period) / self.nb_steps_in_period, 0.0, 1.0)
        table = np.zeros(self.data.shape[:3] + (self.nb_steps_in_period, self.ndim))
        for k in range(self.data.shape[4]):  # Horner
            table = table * t[:, None] + self.data[:, :, :, None, :, k]
        self.table = table

    @staticmethod
    def _convert(pkl_path: Path, npz_path: Path) -> None:
        # Only deserialize the data from the pinned upstream revision.
        raw_bytes = pkl_path.read_bytes()
        expected = "5850c0610ed89e2860e7047f9ee27d8412462e1199752952c3c2a0efd2cb7a25"
        if hashlib.sha256(raw_bytes).hexdigest() != expected:
            raise ValueError("Unexpected reference data. See scripts/fetch_upstream.sh.")
        raw = pickle.loads(raw_bytes)
        entries = {}
        period = fps = None
        for name, entry in raw.items():
            dx, dy, dtheta = (float(s) for s in name.split("_"))
            if period is None:
                period, fps = entry["period"], entry["fps"]
            coeffs = entry["coefficients"]
            assert list(coeffs.keys()) == [f"dim_{i}" for i in range(len(coeffs))]
            entries[(dx, dy, dtheta)] = np.array([np.flip(np.asarray(v)) for v in coeffs.values()])
        dxs = sorted({k[0] for k in entries})
        dys = sorted({k[1] for k in entries})
        dthetas = sorted({k[2] for k in entries})
        sample = next(iter(entries.values()))
        data = np.zeros((len(dxs), len(dys), len(dthetas)) + sample.shape)
        for ix, dx in enumerate(dxs):
            for iy, dy in enumerate(dys):
                for it, dtheta in enumerate(dthetas):
                    data[ix, iy, it] = entries[(dx, dy, dtheta)]
        np.savez(npz_path, dxs=dxs, dys=dys, dthetas=dthetas, data=data, period=period, fps=fps)

    def get(self, dx: np.ndarray, dy: np.ndarray, dtheta: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Reference frames for a batch of commands and phase indices: (n, ndim)."""
        dx = np.clip(dx, *self.dx_range)
        dy = np.clip(dy, *self.dy_range)
        dtheta = np.clip(dtheta, *self.dtheta_range)
        ix = np.argmin(np.abs(self.dxs[None, :] - dx[:, None]), axis=1)
        iy = np.argmin(np.abs(self.dys[None, :] - dy[:, None]), axis=1)
        it = np.argmin(np.abs(self.dthetas[None, :] - dtheta[:, None]), axis=1)
        return self.table[ix, iy, it, i % self.nb_steps_in_period]
