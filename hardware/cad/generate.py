"""Parametric design studies of Quark's V33 body, in millimetres.

Open Duck Mini v2 meshes in upstream/ remain Apache-2.0. See upstream/README.md.
Use Blender in background mode. No head, neck, wiring or fabrication instructions.
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as M
import sensors as H

box, cyl, prism, union, cut, rod, xcyl = M.box, M.cyl, M.prism, M.union, M.cut, M.rod, M.xcyl
INSERT_D, INSERT_DEPTH = M.INSERT_D, M.INSERT_DEPTH  # an M3 heat-set insert, 5 mm outside and 4 mm long
M2_PILOT = 1.7  # pilot diameter for M2 holes

# ---------------------------------------------------------------- the chest: Raspberry Pi 5 (its mechanical drawing: 85 x 56 mm, holes 58 x 49, 3.5 mm in)
PI = {
    "z0": 380.0,
    "y": (-28.0, 28.0),
    "pocket": 3.0,
    "standoff": 3.0,
    "pcb": 1.4,
    "length": 85.0,
    "overhang": 3.0,
    "stack": 16.0,
}  # upright, its USB sockets up, its header to the robot's left
PI_HOLES = [(sy * 24.5, PI["z0"] + z) for sy in (-1, 1) for z in (3.5, 61.5)]
CHEST_IN, CHEST_OUT = M.BODY_FRONT_INNER_X, M.BODY_FRONT_OUTER_X  # 36, 46
CABLE_HOLES = [(sy * 35.0, 411.0) for sy in (-1, 1)]  # over each cliff sensor, beside the computer
CABLE_HOLE_D = 8.0
FIN = {
    "x": 13.0,
    "y": (-41.0, -39.0),
    "z": (416.0, 452.0),
}  # beside the computer: the 5 V regulator is tied to it, so that its lead reaches the computer's pins as it comes

# ---------------------------------------------------------------- the back
PACK = {
    "size": (21.0, 58.0, 72.0),
    "lo": (-134.0, -29.0, 396.0),
}  # 3 x LG MJ1, welded, with its board (Liion Wholesale: at most 72 x 58 x 21 mm)
SEAT_X = PACK["lo"][0]  # the pack's rear face; 1 mm of foam between it and the ribs is in the plate's reach
POST_Y, POST_Z, POST_D = 35.5, (406.0, 438.0), 9.0
PLATE = {"x": (-112.5, -109.5), "z": (400.0, 444.0)}
RIB_Y = 16.0
# the second pack, lying across: 72 mm from side to side, 58 high, 21 thick. Its way in from behind leads over the belly's rim (z 386.0) and under the tongue (447.8, planed to 449.0): 63 mm for pack and ledge
PACK_B = {"lo": (-85.0, -36.0, 388.5), "hi": (-64.0, 36.0, 446.5)}
CRADLE = {
    "ledge": 1.6,
    "wall": 2.0,
    "out": 40.7,
    "back": (-87.0, -85.0),
    "side_gap": 0.6,
}  # out: the belly's own screw bosses leave 41.5 to each side
TONGUE_Z = 449.0
A, B = (
    Vector((-154.0, 0, 460.0)),
    Vector((-115.0, 0, 507.0)),
)  # the back's sloping face, from the CAD's side view
ALONG = (B - A).normalized()
INWARD = Vector((ALONG.z, 0, -ALONG.x))  # into the robot
WALL = 4.5
SWITCH = {
    "d": 20.2,
    "y": 21.0,
    "at": 0.705,
    "face": 2.4,
    "room": 26.0,
    "rise": 3.5,
}  # a round car rocker, 12 V 20 A, that snaps into a 20 mm hole of a thin wall: round it the wall is ``face`` thick
JACK = {
    "d": 13.3,
    "y": -20.0,
    "at": 0.74,
    "face": 4.0,
    "room": 19.2,
    "deep": 15.0,
}  # Same Sky PJ-011A (M13 x 1, 15.8 mm flange, 24 V 5 A); nut outside, 14.6 mm across flats
OLD_PORT = {
    "y": (-33.4, -25.3),
    "s": (28.0, 51.5),
    "screw": (-29.41, 497.85),
    "head": (-160.0, -117.0),
    "head_d": 6.0,
}  # beside it: upstream's slot for a USB-C charger, which this robot has not (closed), and at its upper end the way in for one of the back's screws (which stays)
LEVER = {
    "d": 6.2,
    "y": 0.0,
    "at": 0.72,
}  # Adafruit 3221, a small lever ("fits into any 6 mm hole"): it cuts the 5 V of the microphone board

# ---------------------------------------------------------------- the balance sensor (Adafruit ISM330DHCX 4502 or LSM6DSOX 4438: 25.4 x 17.8 mm, two holes 20.3 mm apart on one long edge)
IMU = {
    "x": -48.0,
    "y": 0.0,
    "pitch": 20.32,
    "edge": 6.35,
}  # flat on the frame's top, its holes to the front, its chip up
FRAME_TOP_Z = 485.8


def patch_slope(y, d0, d1, s=None):
    """A slab inside the back's sloping wall, from ``d0`` to ``d1`` mm in from its outer face, over ``y`` and, along the slope from its lower edge, over ``s``."""
    s0, s1 = s or (6.0, (B - A).length - 3.0)
    pts = [
        A + ALONG * s0 + INWARD * d0,
        A + ALONG * s1 + INWARD * d0,
        A + ALONG * s1 + INWARD * d1,
        A + ALONG * s0 + INWARD * d1,
    ]
    o = prism(
        [(p.x, p.z) for p in reversed(pts)], (-y[1], -y[0])
    )  # drawn in x, z and turned so that the prism runs along y
    o.matrix_world = Matrix.Rotation(math.pi / 2, 4, "X")
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return o


def through(spec):
    """A round hole through the sloping wall, square to it."""
    p = A + ALONG * ((B - A).length * spec["at"]) + Vector((0, spec["y"], 0))
    return rod(p, INWARD, 12.0, spec["d"], back=4.0)


def thinner(spec):
    """Behind that hole: what has to go so that the wall round it is only ``face`` thick."""
    p = A + ALONG * ((B - A).length * spec["at"]) + Vector((0, spec["y"], 0))
    return rod(p + INWARD * (spec["face"] - spec.get("rise", 0)), INWARD, spec.get("deep", 8.0), spec["room"])


def body_front_slim():
    o = M.read_stl(M.PRINT_DIR / "body_front.stl", M.PRINT_OFFSET)
    floor = (
        CHEST_IN + PI["pocket"]
    )  # the computer lies 3 mm deep in the plate, or its sockets would touch the inner frame
    o = cut(o, box((CHEST_IN - 1.0, floor), (PI["y"][0] - 1.5, PI["y"][1] + 1.5), (PI["z0"] - 3.0, 492.0)))
    o = union(o, *[xcyl((floor - PI["standoff"], floor + 1.0), y, z, 6.0) for y, z in PI_HOLES])
    cuts = [xcyl((floor - PI["standoff"] - 1.0, floor + 6.0), y, z, M2_PILOT) for y, z in PI_HOLES]
    cuts += [xcyl((CHEST_IN - 1.0, CHEST_OUT + 1.0), y, z, CABLE_HOLE_D) for y, z in CABLE_HOLES]
    o = union(o, box((FIN["x"], CHEST_IN + 1.0), FIN["y"], FIN["z"]))
    cuts += [
        box((CHEST_IN - 5.0, CHEST_IN - 1.5), (FIN["y"][0] - 1.0, FIN["y"][1] + 1.0), (z - 2.5, z + 2.5))
        for z in (424.0, 444.0)
    ]  # two cable ties go through here and round its free edge
    for sensor in H.sensors():
        if "front" in sensor.name:
            cuts += [
                xcyl((CHEST_OUT - 5.0, CHEST_OUT + 1.0), ear[1], ear[2], INSERT_D)
                for ear in H.bracket(sensor)["ears"]
            ]
    return cut(o, *cuts)


def body_back_slim():
    o = M.read_stl(M.PRINT_DIR / "body_back.stl", M.PRINT_OFFSET)
    # the old pocket's ribs and everything else where the pack goes, but not the outer wall
    room = prism(
        [
            (-141.0, -21.6),
            (-135.6, -27.0),
            (-131.0, -31.2),
            (-111.0, -31.2),
            (-111.0, 31.2),
            (-131.0, 31.2),
            (-135.6, 27.0),
            (-141.0, 21.6),
        ],
        (395.5, 474.0),
    )
    lid = prism(
        [(-131.5, -31.2), (-111.0, -31.2), (-111.0, 31.2), (-131.5, 31.2)], (473.0, 479.0)
    )  # the pocket's top
    o = cut(o, room, lid)
    o = union(
        o, *[box((-141.0, SEAT_X), (s * RIB_Y - 2.0, s * RIB_Y + 2.0), (395.0, 466.0)) for s in (-1, 1)]
    )  # two ribs behind the pack
    o = union(o, patch_slope((-14.0, 14.0), 0.4, WALL - 0.4))  # the old switch's slot
    o = union(o, patch_slope(OLD_PORT["y"], 0.9, WALL - 0.4, OLD_PORT["s"]))
    o = union(
        o, patch_slope((25.3, 33.4), 0.6, WALL - 0.4, (47.0, 56.5))
    )  # the same screw's way in on the other side, where the switch is now
    # Keep the switch clear of the shoulder and its leads clear of the servo board.
    # The seat projects outward while the snap-in lip remains 2.4 mm thick.
    p = A + ALONG * ((B - A).length * SWITCH["at"]) + Vector((0, SWITCH["y"], 0))
    o = union(o, rod(p, INWARD, 2.0, SWITCH["room"] + 3.0, back=SWITCH["rise"]))
    p = A + ALONG * ((B - A).length * JACK["at"]) + Vector((0, JACK["y"], 0))
    o = union(
        o, rod(p + INWARD * 2.0, INWARD, JACK["face"] - 1.9, JACK["room"] + 1.0)
    )  # an even seat for the socket's flange
    o = union(o, *[xcyl((-131.5, PLATE["x"][0]), s * POST_Y, z, POST_D) for s in (-1, 1) for z in POST_Z])
    corner = [
        (-140.0, 36.0),
        (-133.02, 36.0),
        (-127.82, 41.2),
        (-140.0, 41.2),
    ]  # the wall's outer face there is x = y - 169: nothing of the posts stands out of it
    o = cut(
        o,
        *[
            prism(corner if s > 0 else [(x, -y) for x, y in reversed(corner)], (z - 6.0, z + 6.0))
            for s in (-1, 1)
            for z in POST_Z
        ],
    )
    return cut(
        o,
        *[
            xcyl((PLATE["x"][0] - INSERT_DEPTH, PLATE["x"][0] + 1.0), s * POST_Y, z, INSERT_D)
            for s in (-1, 1)
            for z in POST_Z
        ],
        through(SWITCH),
        thinner(SWITCH),
        through(JACK),
        through(LEVER),
        thinner(JACK),
        xcyl(OLD_PORT["head"], *OLD_PORT["screw"], OLD_PORT["head_d"]),
    )  # behind the socket the old charger's rails go, to make room for its flange


def pack_holder():
    """Envelope and slots for the pack holder."""
    (x0, _, z0), (x1, _, z1), c = PACK_B["lo"], PACK_B["hi"], CRADLE
    out, inner, back = c["out"], c["out"] - c["wall"], c["back"]
    (p0, plate), foot = PLATE["x"], z0 - c["ledge"]
    add = [box((p0, plate + 0.01), (-out, out), (foot, PLATE["z"][1]))]
    for s in (-1, 1):
        y = lambda a, b: (s * a, s * b) if s > 0 else (s * b, s * a)  # noqa: B023
        add.append(box((plate, x1), y(inner, out - 0.01), (foot + 0.005, z1)))
        add += [
            box((x, x + 4.0), y(36.0 + c["side_gap"], inner + 0.1), (foot + 0.01, z1 - 0.01))
            for x in (x0 + 1.0, x1 - 5.0)
        ]  # ribs that keep the pack from sliding sideways
        add.append(
            box((back[0], back[1]), y(14.0, 22.0), (foot + 0.02, z1 - 0.02))
        )  # the posts behind which the ties run
    add.append(box((back[0] + 0.01, x1 - 0.01), (-inner - 0.1, inner + 0.1), (foot + 0.03, z0)))  # the ledge
    add.append(box((back[0] + 0.02, back[1] - 0.01), (-inner - 0.1, inner + 0.1), (foot + 0.04, 395.0)))
    add.append(box((back[0] + 0.03, back[1] - 0.02), (-inner - 0.1, inner + 0.1), (416.0, 428.0)))
    add.append(box((back[0] + 0.04, back[1] - 0.03), (-inner - 0.1, inner + 0.1), (z1 - 3.5, z1 - 0.03)))
    cuts = [
        box((plate + 7.0, back[0] - 3.0), (-out - 1.0, out + 1.0), (404.0, 440.0))
    ]  # a window in each side: the pack's leads, and light
    cuts += [
        box((x0 + 4.0, x1 - 5.0), yy, (foot - 1.0, z0 + 1.0))
        for yy in ((-12.0, 12.0), (24.0, 34.0), (-34.0, -24.0))
    ]  # and in the ledge
    cuts += [
        box((back[0] - 1.0, x1 + 1.0), (s * 18.0 - 2.0, s * 18.0 + 2.0), (foot - 1.0, z0 + 0.2))
        for s in (-1, 1)
    ]  # the ties' way under the pack: nothing stands out below the ledge
    cuts += [xcyl((p0 - 1.0, plate + 1.0), s * POST_Y, z, 3.4) for s in (-1, 1) for z in POST_Z]
    for y in (-26.0, -13.0, 0.0, 13.0, 26.0):  # slots for cable ties, 2 x 5 mm, in pairs
        for z in (390.0, 400.5, 412.0, 423.5, 439.5):
            cuts.append(box((p0 - 1, plate + 1), (y - 2.5, y + 2.5), (z - 1.0, z + 1.0)))
    return cut(union(*add), *cuts)


def trunk_top_slim():
    o = M.read_stl(M.PRINT_DIR / "trunk_top.stl", M.PRINT_OFFSET)
    cuts = [
        cyl(
            IMU["x"] + IMU["edge"],
            IMU["y"] + s * IMU["pitch"] / 2,
            (FRAME_TOP_Z - 9.0, FRAME_TOP_Z + 1.0),
            M2_PILOT,
        )
        for s in (-1, 1)
    ]
    cuts += [
        cyl(x, y, (449.6, 459.5), M2_PILOT) for x in (-103.11, -65.99) for y in (-14.0, 14.0)
    ]  # the servo board's posts, drilled deeper for the same M2 x 10
    cuts.append(box((-112.0, -62.6), (-27.0, 27.0), (440.0, TONGUE_Z)))  # the second pack passes under it
    cuts += [
        cyl(5.28, y, (449.9, 456.0), 6.5) for y in (-7.0, 7.0)
    ]  # the two screws onto the frame below: their heads two millimetres deeper, so that they are M3 x 8 like all others
    return cut(o, *cuts)


def foot_side_slim():
    """Upstream's, its two screws into foot_top sunk two millimetres deeper: M3 x 8 instead of M3 x 10. The same part in both feet."""
    o = M.read_stl(M.PRINT_DIR / "foot_side.stl", M.PRINT_OFFSET)
    v = [o.matrix_world @ p.co for p in o.data.vertices]
    s = 1.0 if sum(p.y for p in v) > 0 else -1.0
    return cut(o, *[rod((x, s * 66.0, 223.3), (0, s, 0), 9.1, 6.5) for x in (-62.25, 10.72)])


def cache_slim(side):
    """Upstream's thigh cover, held by the upper spacer's outer two screws. Their heads sit two millimetres deeper, in a collar that reaches into the leg plate's own sinks: M3 x 8 for these as well."""
    o = M.read_stl(M.PRINT_DIR / f"{side}_cache.stl", M.PRINT_OFFSET)
    v = [o.matrix_world @ p.co for p in o.data.vertices]
    s = 1.0 if sum(p.y for p in v) > 0 else -1.0
    at = [(x, 379.6) for x in (-43.06, -27.06)]
    face = 113.0  # the side that lies on the leg plate, whose own sinks reach down to 111.1
    o = cut(o, *[rod((x, s * (face - 1.0), z), (0, s, 0), 5.0, 6.45) for x, z in at])
    o = union(
        o,
        *[rod((x, s * (face - 1.85), z), (0, s, 0), 2.6, 6.1) for x, z in at],
        *[rod((x, s * (face + 0.02), z), (0, s, 0), 0.75, 9.0) for x, z in at],
    )
    return cut(
        o,
        *[rod((x, s * (face - 4.0), z), (0, s, 0), 12.0, 3.4) for x, z in at],
        *[rod((x, s * (face + 0.15), z), (0, s, 0), 12.0, 6.0) for x, z in at],
    )


PARTS = {
    "body_front_slim": body_front_slim,
    "body_back_slim": body_back_slim,
    "pack_holder": pack_holder,
    "trunk_top_slim": trunk_top_slim,
    "foot_side_slim": foot_side_slim,
    "left_cache_slim": lambda: cache_slim("left"),
    "right_cache_slim": lambda: cache_slim("right"),
}
for sensor in H.sensors():
    PARTS[sensor.name] = lambda s=sensor: M.tof_bracket(s)


if __name__ == "__main__":
    if not bpy.app.background:
        raise RuntimeError("Run in Blender background mode to avoid clearing your active scene")
    selected = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    for name in selected or PARTS:
        if name not in PARTS:
            raise ValueError(f"Unknown part {name}. Choose one of {', '.join(PARTS)}")
        M.clear_scene()
        M.export(PARTS[name](), name)
