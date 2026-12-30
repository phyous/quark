"""A take: everything needed to re-render a scene later with a better renderer.

The physics sim knows where every part of the duck is at every instant; a take records that
(one world transform per visible part per frame), the people, the ball, who said what when, and
the sound clips, plus the duck's meshes. ``quark/cinema`` turns a take into a film.

    take.json    static description: parts (mesh file, colour), people, scenery, transcript, audio timeline
    frames.npz   per frame: t, part positions and rotation matrices, people (x, y, heading, walk phase,
                 moving, speaking, gone), ball (x, y, z), head position and direction, focus point
    meshes/      one OBJ per mesh, in the frame MuJoCo uses for that mesh
    audio/       the speech clips referenced by the timeline
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

FPS = 25


class Take:
    def __init__(self, path: str | Path, body, world, meta: dict | None = None):
        self.path = Path(path)
        (self.path / "meshes").mkdir(parents=True, exist_ok=True)
        (self.path / "audio").mkdir(exist_ok=True)
        m = body.model
        self.body, self.world = body, world
        self.geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] <= 2 and m.geom_rgba[g, 3] > 0
                      and m.geom_bodyid[g] > 0]
        parts, written = [], set()
        for g in self.geoms:
            mid = int(m.geom_dataid[g])
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh{mid}"
            if mid not in written:
                written.add(mid)
                v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
                with open(self.path / "meshes" / f"{name}.obj", "w") as fh:
                    fh.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v))
                    fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
            rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
            parts.append(dict(geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}", mesh=f"meshes/{name}.obj",
                              body=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])), rgba=[float(x) for x in rgba]))
        self.meta = dict(fps=FPS, parts=parts, **(meta or {}))
        self.rows = dict(t=[], part_pos=[], part_mat=[], people=[], ball=[], head_pos=[], head_dir=[], focus=[], duck=[], mode=[])

    def frame(self, t: float, s, focus_xy, mode: str) -> None:
        d, w = self.body._data, self.world  # kinematics of this state were just computed by body.state()
        r = self.rows
        r["t"].append(t)
        r["part_pos"].append(d.geom_xpos[self.geoms].copy())
        r["part_mat"].append(d.geom_xmat[self.geoms].copy())
        r["people"].append([[p.pos[0], p.pos[1], p.heading, p.phase, float(p.moving), float(t < p.speaking_until), float(p.gone or getattr(p, "unseen", False))] for p in w.people]
                           or np.zeros((0, 7)))
        b = w.ball
        r["ball"].append([b.pos[0], b.pos[1], b.height] if b is not None else [np.nan] * 3)
        r["head_pos"].append(s.head_pos.copy())
        r["head_dir"].append(s.head_dir.copy())
        r["focus"].append(list(focus_xy) if focus_xy is not None else [np.nan, np.nan])
        r["duck"].append([s.pos[0], s.pos[1], s.pos[2], s.yaw])
        r["mode"].append(mode)

    def close(self, transcript: list[dict], audio: list[tuple], extra: dict | None = None) -> None:
        w = self.world
        clips = []
        for f, t, gain, who in audio:
            dst = self.path / "audio" / Path(f).name
            if not dst.exists():
                shutil.copy(f, dst)
            clips.append(dict(file=f"audio/{dst.name}", t=round(float(t), 3), gain=round(float(gain), 3), who=who))
        self.meta.update(
            people=[dict(id=p.id, name=p.name, kind=p.kind, height=p.height, color=list(p.color)) for p in w.people],
            scenery=[dict(kind=o.kind, pos=[float(o.pos[0]), float(o.pos[1])], radius=o.radius, size=list(o.size),
                          **({"box": list(o.box), "name": o.name, "solid": o.solid} if getattr(w, "house", None) is not None else {})) for o in w.obstacles],
            house=_house(w),
            ball=None if w.ball is None else dict(radius=w.ball.radius),
            transcript=[dict(t=round(x["t"], 2), t_end=round(x["t_end"], 2), who=x["who"], id=x["id"], text=x["text"]) for x in transcript],
            audio=clips, modes=self.rows.pop("mode"), frames=len(self.rows["t"]), **(extra or {}),
        )
        (self.path / "take.json").write_text(json.dumps(self.meta, indent=1))
        np.savez_compressed(self.path / "frames.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in self.rows.items()})


def _house(w) -> dict | None:
    """The house's scenery for the film renderer (None in the park). Kinds in ``scenery`` when indoors: wall, banister,
    stairs_up, sofa, coffee_table, bookshelf, toy_box, counter, table_leg, chair (solid things, most with a ``box`` of
    half sizes), and the places dock, front_door, stairs_down, kitchen, dining_table, rug. Here: the room and its
    floor areas as rectangles (x0, x1, y0, y1), the threshold strip, every toy with its shape and size, small things
    lying about, and the light level (1: day)."""
    house = getattr(w, "house", None)
    if house is None:
        return None
    from . import house as H

    return dict(room=list(H.ROOM), rug=list(H.RUG) if house.floor.rug else None, rug_thickness=H.RUG_THICK, kitchen=list(H.KITCHEN),
                threshold=dict(H.THRESHOLD) if house.floor.threshold else None, stairs_down=list(H.STAIRS_DOWN), stairs_up=list(H.STAIRS_UP),
                dock=list(H.DOCK), front_door=list(H.FRONT_DOOR), dining_table=list(H.DINING_TABLE), light=float(w.light),
                surfaces={k: dict(grip=v[0], soft=v[1]) for k, v in H.SURFACES.items()},
                toys=[dict(kind=t.kind, shape=t.shape, pos=[t.x, t.y], yaw=t.yaw, size=list(t.size), height=t.height, lift=t.lift, color=list(t.color))
                      for t in house.toys],
                things=[dict(id=t.id, what=t.what, pos=[float(t.pos[0]), float(t.pos[1])], color=list(t.color)) for t in w.things])
