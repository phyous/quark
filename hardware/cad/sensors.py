"""Aim the two front range sensors in the CAD frame, in millimetres."""

import math

import numpy as np

FLOOR_Z = 233.7
TOE_X = 34.3
CHEST_FRONT_X = 46.0

BOARD = (
    25.4,
    17.8,
    1.6,
)  # long side, short side, PCB thickness (Adafruit's page: 25.4 x 17.8 x 4.6 mm overall)
BOARD_HOLES = (20.32, 12.7)  # mounting hole pitch along the long and short side; holes 2.5 mm
FOV_DEG = 18.0  # full cone angle (ST datasheet)
STANDOFF = 2.5  # air between bracket face and PCB, for the solder side
BASE_T = 3.0  # bracket material under the lowest corner of the board

# name: (surface it mounts on, aperture height hint, look-ahead beyond toe or heel, lateral aim, lateral position)
LOOK_AHEAD = 200.0  # mm beyond the toes where the front beams meet the floor

FRONT_Y, FRONT_AIM_Y, FRONT_Z = (
    26.0,
    80.0,
    386.0,
)  # sensor centre and where on the floor it aims (ahead of each foot)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


class Sensor:
    """A sensor's pose: board centre ``c``, beam direction ``n``, and the board's in-plane axes ``u`` (long side,
    horizontal) and ``w`` (short side)."""

    def __init__(self, name, c, target, surface_point, surface_normal):
        self.name = name
        self.c = np.asarray(c, float)
        self.target = np.asarray(target, float)
        self.n = unit(self.target - self.c)
        self.u = unit(np.cross([0, 0, 1], self.n))  # horizontal, across the beam
        self.w = np.cross(self.n, self.u)
        self.surface_point, self.surface_normal = np.asarray(surface_point, float), unit(surface_normal)

    @property
    def range_mm(self) -> float:
        return float(np.linalg.norm(self.target - self.c))

    @property
    def depression_deg(self) -> float:
        return math.degrees(math.asin(-self.n[2]))

    @property
    def splay_deg(self) -> float:
        return math.degrees(math.atan2(self.n[1], abs(self.n[0])))

    def board_corners(self, back: float = 0.0) -> np.ndarray:
        """Corners of the board, ``back`` mm behind its front face."""
        hu, hw = BOARD[0] / 2, BOARD[1] / 2
        return np.array(
            [
                self.c - back * self.n + su * hu * self.u + sw * hw * self.w
                for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )

    def hole_centres(self) -> np.ndarray:
        hu, hw = BOARD_HOLES[0] / 2, BOARD_HOLES[1] / 2
        return np.array(
            [self.c + su * hu * self.u + sw * hw * self.w for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        )

    def to_surface(self, p: np.ndarray) -> np.ndarray:
        """Foot of the perpendicular from p onto the mounting surface."""
        return p - np.dot(p - self.surface_point, self.surface_normal) * self.surface_normal

    def footprint_on_floor(self, n_ring: int = 24) -> np.ndarray:
        """Where the edge of the beam's cone meets the floor (walking stance)."""
        half = math.radians(FOV_DEG / 2)
        pts = []
        for k in range(n_ring):
            a = 2 * math.pi * k / n_ring
            dirn = unit(self.n + math.tan(half) * (math.cos(a) * self.u + math.sin(a) * self.w))
            t = (FLOOR_Z - self.c[2]) / dirn[2]
            pts.append(self.c + t * dirn)
        return np.array(pts)


def place(name, c0, target, surface_point, surface_normal) -> Sensor:
    """Slide the sensor out along the surface normal until the back of its board clears the surface by BASE_T."""
    s = Sensor(name, c0, target, surface_point, surface_normal)
    for _ in range(200):
        gap = min(
            np.dot(p - s.surface_point, s.surface_normal) for p in s.board_corners(back=BOARD[2] + STANDOFF)
        )
        if gap >= BASE_T:
            break
        s = Sensor(name, s.c + 0.25 * s.surface_normal, target, surface_point, surface_normal)
    else:
        raise ValueError(f"{name}: insufficient clearance for this board")
    return s


def sensors() -> list[Sensor]:
    out = []
    for side, sgn in (("front_left", 1.0), ("front_right", -1.0)):
        out.append(
            place(
                f"tof_{side}",
                (CHEST_FRONT_X, sgn * FRONT_Y, FRONT_Z),
                (TOE_X + LOOK_AHEAD, sgn * FRONT_AIM_Y, FLOOR_Z),
                (CHEST_FRONT_X, 0.0, FRONT_Z),
                (1.0, 0.0, 0.0),
            )
        )

    return out


EAR = 9.0  # how far the bracket's flange extends past the board's footprint for each screw
EAR_AXIS = {"tof_front_left": "b", "tof_front_right": "b"}  # flange ears above and below


def bracket(s: Sensor) -> dict:
    """Points that define a sensor's bracket: a wedge from the mounting surface up to 'STANDOFF' behind the board,
    on a flange with two screw ears. All in the CAD frame."""
    top = s.board_corners(back=BOARD[2] + STANDOFF)
    foot = np.array([s.to_surface(p) for p in top])
    ns = s.surface_normal
    a = unit(s.u - np.dot(s.u, ns) * ns)
    b = np.cross(ns, a)
    c0 = foot.mean(0)
    ca, cb = (foot - c0) @ a, (foot - c0) @ b
    lo, hi = np.array([ca.min(), cb.min()]), np.array([ca.max(), cb.max()])
    k = 0 if EAR_AXIS[s.name] == "a" else 1
    lo[k] -= EAR
    hi[k] += EAR
    lo[1 - k] -= 1.0
    hi[1 - k] += 1.0
    flange = np.array(
        [
            c0 + x * a + y * b + t * ns
            for t in (0.0, BASE_T)
            for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))
        ]
    )
    mid = (lo + hi) / 2
    ears = []
    for sg in (-1, 1):
        q = mid.copy()
        q[k] = (lo[k] + EAR / 2) if sg < 0 else (hi[k] - EAR / 2)
        ears.append(c0 + q[0] * a + q[1] * b)
    return {
        "wedge": np.concatenate([top, foot]),
        "flange": flange,
        "ears": np.array(ears),
        "normal": ns,
        "bosses": s.hole_centres() - (BOARD[2]) * s.n,
        "board_normal": s.n,
    }
