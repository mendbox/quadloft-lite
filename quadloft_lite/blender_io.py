# SPDX-License-Identifier: GPL-3.0-or-later
"""Read legacy curve objects into world-space polylines; write the result mesh."""
import numpy as np

from . import sample
from .surface import Refusal


def splines(obj):
    """Curve list for one curve object. In Edit Mode the edit data is loaded first."""
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    mat = np.array(obj.matrix_world)
    R, t = mat[:3, :3], mat[:3, 3]

    def world(a):
        return a @ R.T + t

    out = []
    for index, sp in enumerate(obj.data.splines):
        name = obj.name if len(obj.data.splines) == 1 else "%s[%d]" % (obj.name, index)
        if sp.type == "BEZIER":
            n = len(sp.bezier_points)
            if n < 2:
                continue
            co, left, right = np.empty(n * 3, "f"), np.empty(n * 3, "f"), np.empty(n * 3, "f")
            sp.bezier_points.foreach_get("co", co)
            sp.bezier_points.foreach_get("handle_left", left)
            sp.bezier_points.foreach_get("handle_right", right)
            co, left, right = (world(a.reshape(n, 3).astype(float)) for a in (co, left, right))
            pts, hard = sample.bezier(co, left, right, sp.use_cyclic_u)
            on_curve = co
        else:
            n = len(sp.points)
            if n < 2:
                continue
            flat = np.empty(n * 4, "f")
            sp.points.foreach_get("co", flat)
            flat = flat.reshape(n, 4).astype(float)
            on_curve = ()
            co = world(flat[:, :3])
            if sp.type == "POLY":
                pts, hard = sample.poly(co, sp.use_cyclic_u)
                on_curve = co
            else:
                order = min(sp.order_u, n)
                if sp.use_bezier_u and (n % max(order - 1, 1) if sp.use_cyclic_u
                                        else not sp.use_endpoint_u and n == order):
                    # Blender itself draws only the control polygon here
                    raise Refusal("%s: this Bezier NURBS needs a different number of points" % name)
                weights = np.array([p.weight for p in sp.points], float)
                pts, hard = sample.nurbs(co, weights, sp.order_u, sp.use_cyclic_u,
                                         sp.use_endpoint_u, sp.use_bezier_u)
                if pts is None:
                    continue
        curve = sample.Curve(pts, sp.use_cyclic_u, hard, name, (obj.name, index))
        curve.tag = (sp.type, n, int(sp.use_cyclic_u))
        curve.points = on_curve
        out.append(curve)
    return out


def write(obj, result, smooth=True):
    """Positions only when the topology is unchanged, so UVs, weights and attributes survive.
    Otherwise the geometry is replaced and the UVs are written again. Returns True if unchanged."""
    inv = np.array(obj.matrix_world.inverted_safe())
    co = (result.verts @ inv[:3, :3].T + inv[:3, 3]).astype("f").ravel()
    faces = result.faces
    tri = faces[:, 2] == faces[:, 3]
    keep = np.ones(faces.shape, bool)
    keep[tri, 3] = False
    loops = faces[keep]
    me = obj.data
    same = len(me.vertices) == len(result.verts) and len(me.loops) == len(loops) and len(me.polygons) == len(faces)
    if same:
        old = np.empty(len(loops), "i")
        me.loops.foreach_get("vertex_index", old)
        same = np.array_equal(old, loops)
    if same:
        me.vertices.foreach_set("co", co)
    else:
        sizes = keep.sum(axis=1)
        me.clear_geometry()
        me.vertices.add(len(result.verts))
        me.vertices.foreach_set("co", co)
        me.loops.add(len(loops))
        me.loops.foreach_set("vertex_index", loops.astype("i"))
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype("i"))
        me.update(calc_edges=True)
        set_smooth(me, smooth)
    me.update()
    return same


def set_smooth(me, smooth):
    if smooth:
        me.shade_smooth()
    else:
        me.shade_flat()
