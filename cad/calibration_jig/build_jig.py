#!/usr/bin/env python3
"""Calibration jig: a tray the duck lies in on its back, holding all 14 joints at the model's zero pose.

    python cad/calibration_jig/build_jig.py          # needs mujoco, numpy, scipy, trimesh, shapely, manifold3d

The zero pose is the one the studio's Calibrate step asks for (duck flat on its back, every joint at zero), and the
tray's floor is square to the trunk's forward axis, so on a level table it is also step 2 of the IMU calibration
(on its back, beak straight up).

How it holds the duck. Trunk fixed + a foot fixed = that leg's five joints fixed (hip, knee and ankle are not in
line at zero, so the foot's place pins them); trunk fixed + head fixed = the four neck and head joints fixed.
The knee rests hold the thighs directly as well, so the hip pitch does not depend on the feet alone.
The tray's seats, and nothing else touches the duck:
  feet    the heel end of each foot, 16 mm deep: sole against the end wall, both sides, heel on the floor
  knees   the back face of each printed thigh, around the knee, on a flat pad 30 mm long, with a wall outside it
          and one below the knee, 7 mm high
  trunk   the back of the two trunk shells: their sides, their top, and the floor under their rear edges. The
          middle, where the battery sits, is a hole: this build's battery is not the modelled one
  head    the back of the head shells, 18 mm deep, and a wall the head's flat underside leans on
Shins, hips, servos and neck hang free: 2 mm or more from the tray everywhere. A cable running behind a thigh
at the knee would lift that leg off its rest: route it clear before calibrating.

Shape. Every pocket is the duck's own underside seen from behind (lowest point of the duck over each 0.2 mm of
the tray), grown sideways by the clearance: the tray's top surface is never above that, so the duck drops straight
in and nothing can collide in the zero pose. Geometry: the printed parts of OpenMicroDuck's assembly, which is in
the zero pose and coincides with the simulation model's meshes (checked: same outlines), plus the model's servos.

Writes to cad/calibration_jig/out/:
  calibration_jig.stl          one piece, 153 x 248 x 46 mm
  calibration_jig_body.stl     the same in two pieces for beds under 250 mm: feet + trunk (153 x 176 mm) and
  calibration_jig_head.stl     head (83 x 84 mm), joined by a dovetail: lay both on the table, drop one in
  calibration_jig.png          what was built, with the duck drawn in it
All print flat as written, no supports. Units millimetres; duck frame x forward, y left, z up.
"""
import argparse
import os

import mujoco
import numpy as np
import trimesh
from scipy import ndimage
from shapely.geometry import Polygon, box
from scipy.spatial import cKDTree
from shapely import contains_xy as contains

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL = os.path.join(ROOT, "app/assets/microduck/robot_groundcontact.xml")
OMD = os.path.join(os.path.dirname(ROOT), "OpenMicroDuck/cad/openmicroduck-assembly-opt.stl")
OMD_SHIFT = (26.0, 107.5)                 # assembly (x fwd, y up, z right) -> trunk frame: x - 26, y = -z, z = y - 107.5

CELL = 0.2                                # grid of the tray's surface
SIDE, UNDER = 0.3, 0.15                   # clearance beside and under the parts the pockets hold
FREE_SIDE, FREE_UNDER = 1.5, 2.0          # and around everything else (shins, thighs, servos, cables on them)
HOLD = {"ankle_left": None, "ankle_right": None, "jaw_soft": None,          # bodies the pockets hold: all of their
        "trunk_base": ("left_shell", "right_shell", "trunk_base"),          # meshes, or only the ones named (the
        "upper_leg_left": ("upper_leg_left", "upper_leg_rigidity_plate"),   # printed ones: this duck's servos are
        "upper_leg_right": ("upper_leg_right", "upper_leg_rigidity_plate")}  # not the model's)
LEAD = 1.0                                # 45 deg lead-in at the top of every pocket wall
X0, SLAB = -58.0, 2.4                     # underside of the tray (the heels are at x = -51.8) and its floor thickness

# pockets: (name, top of the walls in x, shapely region in (y, z))
FOOT_TOP, KNEE_TOP, TRUNK_TOP, HEAD_TOP, SPINE_TOP = -36.0, -37.0, -33.0, -12.0, -50.0
PLATE = box(-76.5, -112.5, 76.5, 49.0)
HOLE = box(-20.0, -100.0, 20.0, 28.0)                          # battery and the gap between the legs: open
FEET = box(23.5, -112.5, 76.5, -80.0).union(box(-76.5, -112.5, -23.5, -80.0))
KNEES = box(35.0, -58.0, 76.5, -22.0).union(box(-76.5, -58.0, -35.0, -22.0))
TRUNK = box(-40.0, -1.0, 40.0, 49.0).difference(box(-21.0, -1.0, 21.0, 30.0))
SPINE = box(-30.0, 48.0, 30.0, 93.0)
HEAD = box(-52.0, 92.0, 52.0, 136.0)
HEAD_WALL = 6.0                                                # material kept around the head's outline
# dovetail between the two pieces, in the spine: the head piece's tongue widens towards the trunk
CUT_Z, TONGUE = 64.0, [(-9.0, 64.0), (-15.0, 52.0), (15.0, 52.0), (9.0, 64.0)]
JOINT_GAP = 0.3


def lattice(tris, step):
    """Points covering each triangle no further apart than `step`, in batches: yields (points, triangle index)."""
    edge = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(1)
    n = np.maximum(1, np.ceil(edge / step).astype(int))
    for k in np.unique(n):
        which = np.nonzero(n == k)[0]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        keep = a + b <= k
        w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], 1) / k
        batch = max(1, 2_000_000 // len(w))
        for s in range(0, len(which), batch):
            i = which[s:s + batch]
            yield np.einsum("pw,twc->tpc", w, tris[i]).reshape(-1, 3), np.repeat(i, len(w))


def duck():
    """The duck at the zero pose, trunk frame, mm: triangles (n, 3, 3) of the model's meshes and of OpenMicroDuck's
    printed parts, and for each triangle whether it belongs to a part the pockets hold."""
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_forward(m, d)
    tris, hold = [], []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        tris.append(((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) * 1000)[f])
        body, only = m.body(m.geom_bodyid[g]).name, HOLD.get(m.body(m.geom_bodyid[g]).name, ())
        hold.append(np.full(len(f), body in HOLD and (only is None or m.mesh(i).name in only)))
    tris, hold = np.concatenate(tris), np.concatenate(hold)
    if os.path.exists(OMD):                # the printed parts carry no names: each takes its nearest model part's
        o = trimesh.load(OMD)
        v = np.c_[o.vertices[:, 0] - OMD_SHIFT[0], -o.vertices[:, 2], o.vertices[:, 1] - OMD_SHIFT[1]]
        pts, of = zip(*lattice(tris, 1.0))
        dist, k = cKDTree(np.concatenate(pts)).query(v[o.faces].mean(1))
        tris, hold = np.r_[tris, v[o.faces]], np.r_[hold, hold[np.concatenate(of)[k]] & (dist < 1.5)]
    else:
        print(f"no {OMD}: using the simulation model's meshes only")
    return tris, hold


def underside(tris, y, z, top):
    """Lowest x of these triangles over each grid node (nearest node), inf where there is none below `top`."""
    h = np.full((len(y), len(z)), np.inf)
    for p, _ in lattice(tris[tris[:, :, 0].min(1) < top], CELL / 2):
        i = np.rint((p[:, 1] - y[0]) / CELL).astype(int)
        j = np.rint((p[:, 2] - z[0]) / CELL).astype(int)
        ok = (i >= 0) & (i < len(y)) & (j >= 0) & (j < len(z))
        np.minimum.at(h, (i[ok], j[ok]), p[ok, 0])
    return h


def grown(h, side, under):
    """`h` with the duck grown sideways by `side` and down by `under`."""
    r = int(np.ceil(side / CELL))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) * CELL <= side + 1e-9
    return ndimage.minimum_filter(h, footprint=disk, mode="nearest") - under


def surface(held, free, y, z):
    """Top surface of the tray at each node, and which cells have material. `held`, `free`: undersides of the parts
    the pockets hold and of everything else."""
    yy, zz = np.meshgrid(y, z, indexing="ij")
    low = np.minimum(grown(held, SIDE, UNDER), grown(free, FREE_SIDE, FREE_UNDER))
    head = contains(HEAD, yy, zz)
    near = ndimage.distance_transform_edt(~(head & (low < HEAD_TOP))) * CELL <= HEAD_WALL
    regions = [(contains(FEET, yy, zz), FOOT_TOP), (contains(KNEES, yy, zz), KNEE_TOP), (contains(TRUNK, yy, zz), TRUNK_TOP),
               (contains(SPINE, yy, zz), SPINE_TOP), (head & near, HEAD_TOP)]
    inside = (contains(PLATE, yy, zz) & ~contains(HOLE, yy, zz)) | regions[-2][0] | regions[-1][0]
    top = np.full(low.shape, X0 + SLAB)
    for mask, t in regions:
        s = np.where(mask, np.minimum(t, low), -np.inf)
        pocket = mask & (s < t - LEAD)                          # lead-in: walls lean back 45 deg over the last mm
        s = np.minimum(s, t - LEAD + ndimage.distance_transform_edt(~pocket) * CELL)
        top = np.where(mask, np.maximum(top, s), top)
    assert (top <= low)[inside].all(), "the duck reaches below the tray's floor"
    cells = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
    return top, cells


def solid(top, cells, y, z):
    """Watertight mesh of the columns under `top` over `cells`, from x = X0. Returned in print axes (X = duck y,
    Y = duck z, Z = duck x - X0), which is the same handedness, so nothing is mirrored."""
    import manifold3d as mf
    cells = cells.copy()
    while True:                                                 # two cells meeting only at a corner: fill the corner
        a, b, c, d = cells[:-1, :-1], cells[1:, :-1], cells[:-1, 1:], cells[1:, 1:]
        bad = (a & d & ~b & ~c) | (b & c & ~a & ~d)
        if not bad.any():
            break
        for q in (a, b, c, d):
            q |= bad
    ny, nz = top.shape
    idx = np.arange(ny * nz).reshape(ny, nz)
    n = ny * nz
    i, j = np.nonzero(cells)
    a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
    faces = [np.c_[a, b, c], np.c_[a, c, d], np.c_[a + n, c + n, b + n], np.c_[a + n, d + n, c + n]]
    pad = np.pad(cells, 1)
    for di, dj, (p, q) in ((-1, 0, ("d", "a")), (1, 0, ("b", "c")), (0, -1, ("a", "b")), (0, 1, ("c", "d"))):
        open_ = ~pad[1 + di:1 + di + cells.shape[0], 1 + dj:1 + dj + cells.shape[1]][i, j]
        corner = {"a": a, "b": b, "c": c, "d": d}
        u, v = corner[p][open_], corner[q][open_]
        faces += [np.c_[u, u + n, v + n], np.c_[u, v + n, v]]
    yy, zz = np.meshgrid(y, z, indexing="ij")
    verts = np.r_[np.c_[yy.ravel(), zz.ravel(), top.ravel() - X0], np.c_[yy.ravel(), zz.ravel(), np.zeros(n)]]
    faces = np.concatenate(faces)
    used, inv = np.unique(faces, return_inverse=True)
    m = mf.Manifold(mf.Mesh(verts[used].astype(np.float32), inv.reshape(-1, 3).astype(np.uint32)))
    assert m.status() == mf.Error.NoError and m.volume() > 0, m.status()
    m = m.simplify(0.02)
    out = m.to_mesh()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts), process=False)


def pieces(cells, y, z):
    """Cell masks of the body and head pieces: split across the spine with a dovetail, JOINT_GAP between them."""
    yc, zc = np.meshgrid((y[:-1] + y[1:]) / 2, (z[:-1] + z[1:]) / 2, indexing="ij")
    head = box(-200, CUT_Z, 200, 400).union(Polygon(TONGUE))
    return cells & ~contains(head.buffer(JOINT_GAP), yc, zc), cells & contains(head, yc, zc)


def picture(path, top, cells, h, y, z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    node = np.zeros(top.shape, bool)
    for s in (np.s_[:-1, :-1], np.s_[1:, :-1], np.s_[:-1, 1:], np.s_[1:, 1:]):
        node[s] |= cells
    t = np.where(node, top - X0, np.nan)
    fig, ax = plt.subplots(1, 3, figsize=(21, 10), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    shade = LightSource(315, 35).shade(np.nan_to_num(t).T, plt.cm.YlOrBr_r, vert_exag=1.0, dx=CELL, dy=CELL, blend_mode="soft")
    shade[~node.T] = 1
    ext = (y[0], y[-1], z[0], z[-1])
    ax[0].imshow(shade, origin="lower", extent=ext)
    ax[0].set_title("tray from above (duck's right is on the left)")
    im = ax[1].imshow(t.T, origin="lower", extent=ext, cmap="viridis")
    ax[1].contour(y, z, (h < 0).T.astype(float), [0.5], colors="w", linewidths=0.6)
    fig.colorbar(im, ax=ax[1], shrink=0.7, label="height above the table, mm")
    ax[1].set_title("height; white = the duck's outline from behind")
    for a in ax[:2]:
        a.set_xlabel("duck y, mm")
        a.set_ylabel("duck z, mm (head up)")
    for yc, col in ((50.0, "C0"), (30.0, "C2"), (0.0, "C3")):       # side sections: through a foot, a shell wall, the middle
        j = int(round((yc - y[0]) / CELL))
        ax[2].fill_between(z, 0, np.where(node[j], top[j] - X0, np.nan), color=col, alpha=0.35, label=f"tray at y = {yc:.0f}")
        ax[2].plot(z, h[j] - X0, color=col, lw=0.8)
    ax[2].set_ylim(0, 75)
    ax[2].set_aspect("equal")
    ax[2].legend(loc="upper left", fontsize=8)
    ax[2].set_title("side sections: filled = tray, line = the duck's underside")
    ax[2].set_xlabel("duck z, mm")
    ax[2].set_ylabel("above the table, mm")
    fig.tight_layout()
    fig.savefig(path, dpi=70)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    y = np.arange(-76.6, 76.6 + CELL / 2, CELL)
    z = np.arange(-112.6, 136.0 + CELL / 2, CELL)
    tris, hold = duck()
    held, free = underside(tris[hold], y, z, HEAD_TOP + 3), underside(tris[~hold], y, z, HEAD_TOP + 3)
    h = np.minimum(held, free)
    top, cells = surface(held, free, y, z)
    body, head = pieces(cells, y, z)
    for name, c in (("calibration_jig", cells), ("calibration_jig_body", body), ("calibration_jig_head", head)):
        m = solid(top, c, y, z)
        m.export(os.path.join(args.out, name + ".stl"))
        e = m.extents
        print(f"{name + '.stl':26s} {e[0]:5.1f} x {e[1]:5.1f} x {e[2]:4.1f} mm   {m.volume / 1000:5.1f} cm3 solid   "
              f"{len(m.faces):7d} triangles   watertight {m.is_watertight}")
    picture(os.path.join(args.out, "calibration_jig.png"), top, cells, h, y, z)
    # how closely each pocket follows the part it holds, and how near anything else comes to the tray
    yy, zz = np.meshgrid(y, z, indexing="ij")
    node = np.zeros(top.shape, bool)
    for q in (np.s_[:-1, :-1], np.s_[1:, :-1], np.s_[:-1, 1:], np.s_[1:, 1:]):
        node[q] |= cells
    for name, reg, t in (("feet", FEET, FOOT_TOP), ("knees", KNEES, KNEE_TOP), ("trunk", TRUNK, TRUNK_TOP), ("head", HEAD, HEAD_TOP)):
        mask = contains(reg, yy, zz) & node & (held < t)
        gap = (held - top)[mask]
        print(f"{name:6s} held part over the pocket {mask.sum() * CELL * CELL:5.0f} mm2, tray within 0.3 mm under it "
              f"{(gap < 0.3).sum() * CELL * CELL:5.0f} mm2, smallest gap {gap.min():.2f} mm")
    print(f"everything else stays {(free - top)[node & np.isfinite(free)].min():.2f} mm or more above the tray")


if __name__ == "__main__":
    main()
