"""Mesh operations for the Quark shell and sensor bracket studies."""

import math
from pathlib import Path

import bmesh
import bpy
import sensors as H
from mathutils import Vector

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
PRINT_DIR = HERE / "upstream"
PRINT_OFFSET = (-19.0, 0.0, 464.85)
INSERT_D, INSERT_DEPTH = 4.2, 7.0
BODY_FRONT_INNER_X, BODY_FRONT_OUTER_X = 36.0, 46.0
TOF_PILOT_D = 1.7


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def box(x, y, z):
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2)
    )
    o = bpy.context.active_object
    o.scale = (x[1] - x[0], y[1] - y[0], z[1] - z[0])
    bpy.ops.object.transform_apply(scale=True)
    return o


def cyl(cx, cy, z, d):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=48, radius=d / 2, depth=z[1] - z[0], location=(cx, cy, (z[0] + z[1]) / 2)
    )
    return bpy.context.active_object


def prism(outline, z):
    mesh = bpy.data.meshes.new("prism")
    n = len(outline)
    verts = [(x, y, z[0]) for x, y in outline] + [(x, y, z[1]) for x, y in outline]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))] + [
        (i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)
    ]
    mesh.from_pydata(verts, [], faces)
    o = bpy.data.objects.new("prism", mesh)
    bpy.context.collection.objects.link(o)
    return o


def boolean(a, b, op):
    m = a.modifiers.new("b", "BOOLEAN")
    m.operation, m.object, m.solver = op, b, "MANIFOLD"  # closed inputs give a closed result
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(b, do_unlink=True)
    return a


def union(a, *others):
    for b in others:
        boolean(a, b, "UNION")
    return a


def cut(a, *others):
    for b in others:
        boolean(a, b, "DIFFERENCE")
    return a


def clean(obj) -> None:
    """Merge coincident vertices and drop sliver faces left by the booleans."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-3)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-3)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()


def export(obj, name):
    """Export one design study in the original CAD frame."""
    clean(obj)
    obj.data.calc_loop_triangles()
    if not obj.data.loop_triangles:
        raise ValueError(f"{name}: empty mesh")
    OUT.mkdir(exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.stl_export(
        filepath=str(OUT / f"{name}.stl"),
        export_selected_objects=True,
        global_scale=1.0,
        forward_axis="Y",
        up_axis="Z",
    )
    print(f"{name}: {len(obj.data.loop_triangles)} triangles")


def read_stl(path, offset):
    """A binary STL as a Blender object, moved by ``offset``."""
    import struct

    raw = path.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    verts, faces, index = [], [], {}
    for i in range(n):
        rec = struct.unpack("<12f", raw[84 + 50 * i : 84 + 50 * i + 48])
        f = []
        for k in range(3):
            v = tuple(round(rec[3 + 3 * k + a] + offset[a], 4) for a in range(3))
            f.append(index.setdefault(v, len(index)))
            if f[-1] == len(verts):
                verts.append(v)
        if len(set(f)) == 3:
            faces.append(f)
    mesh = bpy.data.meshes.new(path.stem)
    mesh.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(path.stem, mesh)
    bpy.context.collection.objects.link(o)
    return o


def xcyl(x, cy, cz, d):
    """A cylinder along the x axis."""
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=48,
        radius=d / 2,
        depth=x[1] - x[0],
        location=((x[0] + x[1]) / 2, cy, cz),
        rotation=(0.0, math.pi / 2, 0.0),
    )
    return bpy.context.active_object


def hull(points):
    bm = bmesh.new()
    for q in points:
        bm.verts.new(tuple(float(x) for x in q))
    bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("hull")
    bm.to_mesh(mesh)
    bm.free()
    o = bpy.data.objects.new("hull", mesh)
    bpy.context.collection.objects.link(o)
    return o


def rod(centre, direction, length, d, back=0.0):
    """A cylinder of diameter ``d`` from ``back`` mm behind ``centre`` to ``length`` mm ahead of it along ``direction``."""
    direction = Vector(tuple(float(x) for x in direction)).normalized()
    mid = Vector(tuple(float(x) for x in centre)) + direction * ((length - back) / 2)
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=d / 2, depth=length + back, location=mid)
    o = bpy.context.active_object
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(direction)
    bpy.context.view_layer.update()
    return o


def tof_bracket(sensor):
    """A wedge that holds a sensor board at its aiming angle, on a flange with two M3 ears. The board sits on four
    bosses."""
    b = H.bracket(sensor)
    n = b["board_normal"]
    wedge = b["wedge"].copy()
    wedge[4:] += 1.0 * b["normal"]  # the wedge's foot ends inside the flange, so the two share no face
    o = union(hull(wedge), hull(b["flange"]))
    top = b["bosses"] - H.STANDOFF * n  # boss feet, on the wedge's top face
    o = union(o, *[rod(q, n, H.STANDOFF, 5.0, back=0.5) for q in top])
    holes = [rod(q, -n, 7.0, TOF_PILOT_D, back=H.STANDOFF + 1.0) for q in b["bosses"]]
    ears = [rod(q, b["normal"], H.BASE_T + 1.0, 3.4, back=1.0) for q in b["ears"]]
    return cut(o, *holes, *ears)
