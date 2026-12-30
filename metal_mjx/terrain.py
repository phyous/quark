"""What lies on the floor: toys, door strips and rugs, for the physics core's ``collide_terrain``.

The floor of a training world (duck/rugged.py) is a plane with rounded things on it. Here they are:

    sphere caps     a toy underfoot: a sphere of radius r whose top stands ``h`` proud of the floor
    ridges          a door strip: the same with a horizontal axis segment (a capsule lying in the floor)
    rugs            strips of raised floor, ``h`` thick, with a rounded lip along each edge

One field of shapes is shared by all environments (their places are the same in every world, as in
``duck.rugged.lumpy_model``); what an environment has of its own is how far each shape stands proud of its
floor (0: not there) and how thick its rugs are. In the kernel that is two buffers: ``shared`` (a grid over a
square tile of floor, each cell listing the shapes a foot centred there could touch, then the shapes) and
``rows`` (one row per environment: every shape's height, then the rug's thickness). The tile repeats.

A foot finds its cell from its position, so it tests only the few shapes near it. The grid lists a shape in
every cell from which a foot could reach it, at the shape's largest footprint over all environments.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

LINE_CONTACT = 0.008  # a capsule touches a sole along a line (two contacts) if the line is longer than this
SHAPE_WIDTH = 6  # x0, y0, ex, ey, radius, kind (0: sphere, 1: capsule from (x0, y0) to (x0 + ex, y0 + ey))


@dataclasses.dataclass
class Rug:
    """Strips of raised floor: a point (x, y) is on a rug where ``(x nx + y ny - offset) mod period < width``.
    Each edge of a strip has a rounded lip of radius ``lip`` x the rug's thickness (1: a quarter round as tall
    as the rug; smaller: a sharper edge), or more for a thick rug: no more than ``face`` metres of vertical face
    are left under the lip (the foot's own rim is 8 mm up its bevel, so a lower face is never met)."""

    nx: float = 1.0
    ny: float = 0.0
    offset: float = 0.3
    width: float = 0.6
    period: float = 1.2
    lip: float = 0.5
    face: float = 0.006


@dataclasses.dataclass
class Terrain:
    """``shapes``: (N, 5) x0, y0, x1, y1, radius (a sphere has both ends equal). ``heights``: (environments, N),
    how far each shape's top is above the floor in each environment (<= 0: absent). ``rug`` and ``rug_height``
    (per environment, 0: no rug). ``half``: half the side of the tile of floor the shapes lie on.
    ``ntc``: contact points a foot can have with all of this at once (the deepest are kept)."""

    shapes: np.ndarray
    heights: np.ndarray
    half: float = 2.0
    ntc: int = 4
    rug: Rug | None = None
    rug_height: np.ndarray | None = None
    cells: int = 64  # the grid is cells x cells
    geoms: tuple = ()  # the MuJoCo geoms these shapes stand for (the model's own collision pairs with them are dropped)
    shared: np.ndarray = None  # set by pack()
    rows: np.ndarray = None
    slots: int = 0  # shape ids a grid cell can hold

    def __post_init__(self):
        self.shapes = np.asarray(self.shapes, dtype=np.float64).reshape(-1, 5)
        self.heights = np.atleast_2d(np.asarray(self.heights, dtype=np.float64))
        assert self.heights.shape[1] == len(self.shapes), (self.heights.shape, self.shapes.shape)
        n = self.heights.shape[0]
        self.rug_height = np.zeros(n) if self.rug_height is None else np.asarray(self.rug_height, dtype=np.float64).reshape(n)
        if self.rug is None:
            assert not self.rug_height.any(), "rug heights without a rug"
            self.rug = Rug()

    @property
    def n_env(self) -> int:
        return self.heights.shape[0]

    def footprint(self) -> np.ndarray:
        """Each shape's largest half-width at floor level over the environments."""
        r = self.shapes[:, 4]
        h = np.clip(self.heights.max(axis=0), 0.0, None)
        return np.where(h >= r, r, np.sqrt(np.clip(2 * r * h - h * h, 0.0, None)))

    def pack(self, reach: float) -> dict:
        """Builds ``shared`` and ``rows`` for feet whose hull stays within ``reach`` of their geom's origin.
        Returns the sizes and constants the kernel needs (model.py puts them in the prelude)."""
        G, tile = self.cells, 2 * self.half
        cell = tile / G
        N = len(self.shapes)
        a = self.footprint()
        lists: list[list[int]] = [[] for _ in range(G * G)]
        centres = (np.arange(G) + 0.5) * cell - self.half
        for i in range(N):
            if a[i] <= 0:
                continue
            p0, p1 = self.shapes[i, 0:2], self.shapes[i, 2:4]
            rad = a[i] + reach + cell * np.sqrt(0.5)  # a foot anywhere in the cell: its centre is within half a diagonal of the cell's
            lo, hi = np.minimum(p0, p1) - rad, np.maximum(p0, p1) + rad
            ix = np.arange(int(np.floor((lo[0] + self.half) / cell)), int(np.floor((hi[0] + self.half) / cell)) + 1)
            iy = np.arange(int(np.floor((lo[1] + self.half) / cell)), int(np.floor((hi[1] + self.half) / cell)) + 1)
            if len(ix) > G or len(iy) > G:
                raise ValueError("a shape is as large as the tile")
            cx, cy = np.meshgrid(ix * cell + 0.5 * cell - self.half, iy * cell + 0.5 * cell - self.half, indexing="ij")
            e = p1 - p0
            ee = float(e @ e)
            t = np.zeros_like(cx) if ee == 0 else np.clip(((cx - p0[0]) * e[0] + (cy - p0[1]) * e[1]) / ee, 0.0, 1.0)
            near = np.hypot(cx - p0[0] - t * e[0], cy - p0[1] - t * e[1]) <= rad
            for jx, jy in zip(*np.nonzero(near)):
                lists[(iy[jy] % G) * G + (ix[jx] % G)].append(i)
        S = max(1, max(len(x) for x in lists))
        grid = np.full((G * G, S), -1.0)
        for c, ids in enumerate(lists):
            grid[c, : len(ids)] = ids
        sh = np.zeros((max(N, 1), SHAPE_WIDTH))
        if N:
            sh[:, 0:2] = self.shapes[:, 0:2]
            sh[:, 2:4] = self.shapes[:, 2:4] - self.shapes[:, 0:2]
            sh[:, 4] = self.shapes[:, 4]
            sh[:, 5] = (np.abs(sh[:, 2:4]).sum(axis=1) > 0).astype(float)
        self.slots = S
        self.shared = np.concatenate([grid.reshape(-1), sh.reshape(-1)]).astype(np.float32)
        self.rows = np.concatenate([self.heights, self.rug_height[:, None]], axis=1).astype(np.float32)
        del centres
        r = self.rug
        nn = float(np.hypot(r.nx, r.ny))
        return dict(
            sizes=dict(TER_G=G, TER_S=S, TER_NSHAPE=N, TER_SHAPES=G * G * S, TER_SW=SHAPE_WIDTH, TER_NROW=N + 1,
                       TER_RUG=int(bool(self.rug_height.any()))),
            scalars=dict(TER_HALF=self.half, TER_TILE=tile, TER_ICELL=1.0 / cell, TER_REACH=reach,
                         RUG_NX=r.nx / nn, RUG_NY=r.ny / nn, RUG_OFF=r.offset, RUG_W=r.width, RUG_PERIOD=r.period, RUG_LIP=r.lip,
                         RUG_FACE=r.face, RUG_SPAN=0.15),
        )


def hull_faces(cm: dict) -> dict:
    """The faces of a convex hull (model._convex_mesh) as the kernel's ``hull_point`` wants them: outward unit
    normals, plane offsets, and each face's distinct vertices in order, anticlockwise seen from outside."""
    vert, faces, normals = cm["vert"], cm["face"], cm["face_normal"]
    centre = vert.mean(axis=0)
    fn, fo, fv, fnv = [], [], [], []
    width = faces.shape[1]
    for f, n in zip(faces, normals):
        idx = [int(f[0])]
        for i in f[1:]:
            if int(i) != idx[-1] and int(i) != idx[0]:
                idx.append(int(i))
        n = n / np.linalg.norm(n)
        if n @ (centre - vert[idx[0]]) > 0:
            n = -n
        mid = vert[idx].mean(axis=0)
        a, b = vert[idx[0]], vert[idx[1]]
        if np.cross(n, b - a) @ (mid - a) < 0:  # the inside of the polygon must be to the left of every edge
            idx = idx[::-1]
        for i in range(len(idx)):
            a, b = vert[idx[i]], vert[idx[(i + 1) % len(idx)]]
            assert np.cross(n, b - a) @ (mid - a) > 0, "a hull face is not convex"
        fn.append(n)
        fo.append(float(n @ vert[idx[0]]))
        fnv.append(len(idx))
        fv.append(idx + [idx[-1]] * (width - len(idx)))
    lo, hi = vert.min(axis=0), vert.max(axis=0)
    half = (hi - lo) / 2
    thin = int(np.argmin(half))
    return dict(vert=vert, fn=np.array(fn), fo=np.array(fo), fv=np.array(fv, dtype=int), fnv=np.array(fnv, dtype=int),
                center=(hi + lo) / 2, half=half, axes=np.array([thin] + [k for k in range(3) if k != thin], dtype=int),
                reach=float(np.linalg.norm(vert, axis=1).max()))


def from_models(base: mujoco.MjModel, models: list, ntc: int = 4, half: float = 2.0, rug: Rug | None = None,
                rug_height: np.ndarray | None = None) -> Terrain:
    """The terrain of a batch of MuJoCo models that differ in how deep each floor shape is sunk (duck.rugged):
    every sphere and every lying cylinder on the floor's body other than the plane itself. Their places come
    from ``base``, each environment's heights from its own model."""
    plane = [g for g in range(base.ngeom) if base.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and base.body_weldid[base.geom_bodyid[g]] == 0]
    if len(plane) != 1:
        raise ValueError("terrain needs exactly one static plane")
    body = base.geom_bodyid[plane[0]]
    floor_z = float(base.geom_pos[plane[0], 2])
    shapes, geoms = [], []
    for g in np.flatnonzero(base.geom_bodyid == body):
        t, size, pos = base.geom_type[g], base.geom_size[g], base.geom_pos[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            shapes.append([pos[0], pos[1], pos[0], pos[1], size[0]])
        elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, base.geom_quat[g])
            axis = mat.reshape(3, 3)[:, 2]
            if abs(axis[2]) > 1e-6:
                raise ValueError(f"geom {base.geom(g).name}: only cylinders lying in the floor are terrain")
            shapes.append([*(pos[:2] - size[1] * axis[:2]), *(pos[:2] + size[1] * axis[:2]), size[0]])
        else:
            continue
        geoms.append(int(g))
    shapes = np.array(shapes).reshape(-1, 5)
    gi = np.array(geoms, dtype=int)
    heights = np.stack([m.geom_pos[gi, 2] + shapes[:, 4] - floor_z for m in models]) if len(gi) else np.zeros((len(models), 0))
    return Terrain(shapes=shapes, heights=heights, half=half, ntc=ntc, rug=rug, rug_height=rug_height, geoms=tuple(geoms))
