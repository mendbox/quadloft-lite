# SPDX-License-Identifier: GPL-3.0-or-later
"""Create surfaces and keep them in step with their source curves."""
import json
import math
import time
import traceback

import bpy
from bpy.app.handlers import persistent

from . import blender_io, surface

# what a build decides and the next one reuses
STATE = {"dirty": set(), "scheduled": False, "writing": False, "last_ms": 0.0, "rebuilds": 0, "errors": []}


def _load(q):
    d = json.loads(q.data) if q.data else {}
    c = d.get("counts")
    if c and "sides" in c:
        d["counts"] = {tuple(k): v for k, v in c["sides"]}
    if d.get("links"):
        d["links"] = [(tuple(k), *rest) for k, *rest in d["links"]]
    if d.get("order"):
        d["order"] = [tuple(k) for k in d["order"]]
    # 0.1.0 loft or sweep with the automatic size: 32 around, whatever happened to the curves since
    if (q.edge_size and c and c.get("M") == 32 and d.get("kind") in ("LOFT", "SWEEP")
            and not d.get("edge_manual") and "auto_edge" not in d and "legacy_auto" not in d):
        d["legacy_auto"] = q.edge_size
    return d


def _store(q, d):
    d = dict(d)
    c = d.get("counts")
    if c and "M" not in c and "two" not in c:
        d["counts"] = {"sides": [[list(k), v] for k, v in c.items()]}
    q.data = json.dumps(d)


def read(sources):
    curves = []
    for number, obj in enumerate(sources):
        for c in blender_io.splines(obj):
            c.key = (number, c.key[1])  # survives renaming the object
            curves.append(c)
    return curves


def _signature(curves):
    """What identifies each spline: [source, index, shape tag, centroid, first end, last end]."""
    return [[c.key[0], c.key[1], list(c.tag), *[[float(x) for x in p] for p in
             (c.pts.mean(axis=0), c.pts[0], c.pts[-1])]] for c in curves]


def _moved_keys(old, new):
    """{old key: new key} when splines were added, removed or renumbered, else None."""
    if not old or sorted((a[0], a[1], a[2]) for a in old) == sorted((b[0], b[1], b[2]) for b in new):
        return None

    def distance(a, b):
        ends = min(math.dist(a[4], b[4]) + math.dist(a[5], b[5]), math.dist(a[4], b[5]) + math.dist(a[5], b[4]))
        return math.dist(a[3], b[3]) + ends

    pairs = sorted((distance(a, b), a[1] != b[1], i, j) for i, a in enumerate(old) for j, b in enumerate(new)
                   if a[0] == b[0])
    used_old, used_new, moved = set(), set(), {}
    for _, _, i, j in pairs:
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            moved[(old[i][0], old[i][1])] = (new[j][0], new[j][1])
    same_set = len(old) == len(new) == len(moved)
    return None if same_set and all(a == b for a, b in moved.items()) else moved


def _renumber(q, d, curves):
    """Spline numbers changed: move the section switches along and forget what used the numbers."""
    moved = _moved_keys(d.get("curves"), _signature(curves))
    if moved is None:
        return
    for name in ("counts", "links", "node_at", "loops", "winding"):
        d.pop(name, None)
    state = [(*moved[(it.src, it.spline)], it.label, it.enabled, it.flip) for it in q.sections
             if (it.src, it.spline) in moved]
    state += [(c.key[0], c.key[1], c.name, True, False) for c in curves if c.key not in set(moved.values())
              and q.sections]
    restore_sections(q, state)
    if d.get("pinned"):
        d["order"] = [(s[0], s[1]) for s in state]
    else:
        d.pop("order", None)


def restore_sections(q, state):
    writing, STATE["writing"] = STATE["writing"], True
    try:
        q.sections.clear()
        for src, spline, label, enabled, flip in state:
            item = q.sections.add()
            item.src, item.spline, item.label = src, spline, label
            item.enabled, item.flip = enabled, flip
    finally:
        STATE["writing"] = writing


def _settings(q, d):
    counts_mode = q.density == "COUNTS"
    # 0.1.0 wrote the automatic size into the property: unless the user typed it, it stays automatic
    edge = q.edge_size
    unsure = bool(edge) and not d.get("edge_manual")
    if unsure and edge == d.get("legacy_auto"):
        edge, unsure = 0.0, False
    s = surface.Settings(mode=q.mode, built=d.get("kind"), edge_size=edge, maybe_auto=unsure,
                         join=q.join if q.join > 0 else -1.0, smooth=q.smooth, closed=q.closed,
                         flip=q.flip, u=q.u if counts_mode else 0, v=q.v if counts_mode else 0,
                         counts=d.get("counts"), links=d.get("links"), node_at=d.get("node_at"),
                         twist=q.twist, by_name=q.order_by == "NAME",
                         winding=d.get("winding"), order=d.get("order"))
    if q.sections:
        if d.get("order"):  # dropped by Refresh: then the order is found anew
            s.order = [(it.src, it.spline) for it in q.sections]
        s.flips = {(it.src, it.spline) for it in q.sections if it.flip}
        s.skip = {(it.src, it.spline) for it in q.sections if not it.enabled}
    return s


def _sync_sections(q, curves, result):
    """The list shows the loft order; switched-off curves stay in it, below the used ones."""
    if result.kind != "LOFT":
        q.sections.clear()
        return
    old = [(it.src, it.spline) for it in q.sections]
    state = {(it.src, it.spline): (it.enabled, it.flip) for it in q.sections}
    names = {c.key: c.name for c in curves}
    keys = list(result.order)
    off = [k for k in old if k in names and not state[k][0]]
    for k in off:  # keep a switched-off curve where it was
        keys.insert(min(old.index(k), len(keys)), k)
    labels = [names[k] for k in keys]
    if keys == old and labels == [it.label for it in q.sections]:
        return
    q.sections.clear()
    for k, label in zip(keys, labels):
        item = q.sections.add()
        item.src, item.spline, item.label = k[0], k[1], label
        item.enabled, item.flip = state.get(k, (True, False))  # silent: we are inside rebuild()
    q.section_index = min(q.section_index, len(q.sections) - 1)


def sources_of(obj):
    return [item.obj for item in obj.quadloft_lite.sources]


def surfaces():
    return [o for o in bpy.data.objects if o.type == "MESH" and o.quadloft_lite.sources]


def rebuild(obj):
    """Rebuild one surface from its curves. Raises surface.Refusal; the old mesh is then kept."""
    writing, STATE["writing"] = STATE["writing"], True  # our own writes must not trigger anything
    try:
        return _rebuild(obj)
    finally:
        STATE["writing"] = writing


def _rebuild(obj):
    q = obj.quadloft_lite
    if obj.mode == "EDIT":
        q.status = "Paused: leave Edit Mode on the surface"
        return None
    sources = sources_of(obj)
    if any(src is None or not src.users_scene or type(src.data) is not bpy.types.Curve for src in sources):
        raise surface.Refusal("Source curve missing: use Re-link or Freeze")
    start = time.perf_counter()
    curves = read(sources)
    d = _load(q)
    _renumber(q, d, curves)
    s = _settings(q, d)
    result = surface.build(curves, s)
    had_weights = bool(obj.vertex_groups)
    same = blender_io.write(obj, result, q.shade_smooth)
    if same:
        blender_io.set_smooth(obj.data, q.shade_smooth)
    _sync_sections(q, curves, result)
    q.cyclic = result.cyclic_sections
    d.update(kind=result.kind, counts=result.counts, winding=result.winding, curves=_signature(curves))
    if s.maybe_auto and s.auto_edge:
        d["legacy_auto"] = q.edge_size
    d["auto_edge"] = s.edge_size if s.auto_edge else 0.0  # shown on the panel
    if result.links:
        d.update(links=result.links, node_at=result.node_at)
    if result.kind == "LOFT":
        d.update(order=result.order)
    _store(q, d)
    ms = (time.perf_counter() - start) * 1000.0
    STATE["last_ms"] = ms
    STATE["rebuilds"] += 1
    warnings = list(dict.fromkeys(result.warnings))
    if any(o.data.shape_keys or o.modifiers for o in sources):
        warnings.append("curve modifiers and shape keys are ignored")
    if had_weights and not same:
        warnings.append("vertex groups were reset: the face count changed")
    if obj.data.shape_keys:
        warnings.append("The surface has shape keys, so it cannot follow the curves: Freeze it first")
    q.warnings = "\n".join(warnings)
    q.error = ""
    kind = ("Loft: %d sections" % len(result.order) if result.kind == "LOFT"
            else "Patch: %d" % result.patches)
    q.status = "%s, %d verts, %d faces, %.0f ms" % (kind, len(result.verts), len(result.faces), ms)
    return result


def rebuild_safe(obj):
    """Rebuild and put any problem on the panel instead of raising."""
    try:
        return rebuild(obj)
    except surface.Refusal as error:
        message = str(error)
    except Exception as error:  # a broken surface must not stop the others
        traceback.print_exc()
        message = repr(error)
    obj.quadloft_lite.error = message
    STATE["errors"].append(message)
    del STATE["errors"][:-20]
    return None


def forget(q, names):
    d = _load(q)
    for name in names:
        d.pop(name, None)
    _store(q, d)


def edge_typed(q):
    """Edge Size was set by hand (or by an example): remember that it is not an automatic one."""
    d = _load(q)
    d.pop("legacy_auto", None)
    d.pop("counts", None)
    d["edge_manual"] = q.edge_size > 0
    _store(q, d)


def setting_changed(obj, drop=()):
    q = obj.quadloft_lite
    if STATE["writing"] or not q.sources:
        return
    if drop:
        forget(q, drop)
    rebuild_safe(obj)


def create(context, sources, **settings):
    """New surface object from curve objects. Raises surface.Refusal and leaves nothing behind."""
    me = bpy.data.meshes.new("QuadLoft")
    obj = bpy.data.objects.new("QuadLoft", me)
    context.collection.objects.link(obj)
    q = obj.quadloft_lite
    writing, STATE["writing"] = STATE["writing"], True
    try:
        for source in sources:
            q.sources.add().obj = source
        for key, value in settings.items():
            setattr(q, key, value)
        result = rebuild(obj)
    except Exception:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(me)
        raise
    finally:
        STATE["writing"] = writing
    return obj, result


def _flush():
    if bpy.app.is_job_running("RENDER"):
        return 0.5
    try:
        dirty, STATE["dirty"] = STATE["dirty"], set()
        bpy.context.view_layer.update()  # after undo the source matrices are not evaluated yet
        STATE["writing"] = True
        for name in dirty:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.quadloft_lite.sources and obj.quadloft_lite.live:
                rebuild_safe(obj)
        bpy.context.view_layer.update()
    finally:
        STATE["writing"] = False
        STATE["scheduled"] = False
    _schedule()  # anything that changed meanwhile
    return None


def _schedule():
    if STATE["dirty"] and not STATE["scheduled"]:
        STATE["scheduled"] = True
        delay = 0.15 if STATE["last_ms"] > 50.0 else 0.0
        bpy.app.timers.register(_flush, first_interval=delay)


@persistent
def on_depsgraph(scene, depsgraph):
    if STATE["writing"] or bpy.app.is_job_running("RENDER"):
        return
    changed = {u.id.original for u in depsgraph.updates
               if (u.is_updated_geometry or u.is_updated_transform)
               and isinstance(u.id, (bpy.types.Object, bpy.types.Curve))}
    if not changed:
        return
    moved = {u.id.original for u in depsgraph.updates if u.is_updated_transform}
    for obj in surfaces():
        if not obj.quadloft_lite.live:
            continue
        # moved by hand (its mesh is in local space), or back from a pause in Edit Mode
        if obj in moved or (obj in changed and obj.mode != "EDIT" and obj.quadloft_lite.status.startswith("Paused")):
            STATE["dirty"].add(obj.name)
        for source in sources_of(obj):
            if source is not None and (source in changed or source.data in changed):
                STATE["dirty"].add(obj.name)
    _schedule()


@persistent
def on_history(*_args):
    """Undo and redo restore an older mesh: bring every live surface back in step."""
    STATE["scheduled"] = False
    STATE["dirty"] = {o.name for o in surfaces() if o.quadloft_lite.live}
    _schedule()


@persistent
def on_load(*_args):
    """A pending timer is dropped when a file is loaded."""
    STATE.update(dirty=set(), scheduled=False, writing=False)
    for obj in surfaces():
        _find_legacy_auto(obj)


def _find_legacy_auto(obj):
    """A file from 0.1.0: recognise its automatic size now, while the curves are still as they were saved."""
    q = obj.quadloft_lite
    d = _load(q)
    if q.density == "COUNTS" and d.get("kind") == "PATCH" and "auto_edge" not in d:
        _find_ignored_counts(obj, d)
    if not q.edge_size or d.get("edge_manual") or "legacy_auto" in d or "auto_edge" in d:
        return
    try:
        s = _settings(q, d)
        surface.build(read(sources_of(obj)), s)
    except Exception:  # a broken surface is reported when it is rebuilt
        return
    if s.auto_edge:
        d["legacy_auto"] = q.edge_size
        _store(q, d)


def _find_ignored_counts(obj, d):
    """0.1.0 ignored U and V on three-sided and two-curve patches: show the density the mesh really has."""
    q = obj.quadloft_lite

    def size(u, v):
        s = _settings(q, d)
        s.u, s.v, s.counts = u, v, None if u or v else d.get("counts")
        sources = sources_of(obj)
        curves = read(sources)
        if q.mode != "SWEEP" and q.guide:  # as in the rebuild: a left-over path is not a section
            curves = [c for c in curves if sources[c.key[0]] != q.guide] or curves
        return len(surface.build(curves, s).verts)

    try:
        have = len(obj.data.vertices)
        ignored = size(0, 0) == have and size(q.u, q.v) != have
    except Exception:  # a broken surface is reported when it is rebuilt
        return
    if ignored:
        writing, STATE["writing"] = STATE["writing"], True  # no rebuild: the mesh stays as saved
        try:
            q.density = "EDGE"
        finally:
            STATE["writing"] = writing


HANDLERS = (("load_post", on_load), ("depsgraph_update_post", on_depsgraph), ("undo_post", on_history),
            ("redo_post", on_history))


def register():
    for name, fn in HANDLERS:
        hooks = getattr(bpy.app.handlers, name)
        if fn not in hooks:
            hooks.append(fn)


def unregister():
    for name, fn in HANDLERS:
        hooks = getattr(bpy.app.handlers, name)
        if fn in hooks:
            hooks.remove(fn)
    if bpy.app.timers.is_registered(_flush):
        bpy.app.timers.unregister(_flush)
    STATE.update(dirty=set(), scheduled=False, writing=False)
