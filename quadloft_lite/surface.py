# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves + settings -> vertices and faces: one patch or a loft. Pure numpy, no bpy."""
import math
import re

import numpy as np

from . import coons, graph, loft, touch
from .const import EDGE_REL, JOIN_REL, LOFT_EDGE_REL, LOOP_REL, MAX_SEGMENTS, MAX_VERTS
from .resample import Side, arclen


class Refusal(Exception):
    pass


class Settings:
    def __init__(self, **kw):
        self.mode = "AUTO"        # what the user asked for
        self.built = None         # "PATCH" or "LOFT" of the last build, kept while editing
        self.u = self.v = 0       # Counts density: > 0 replaces Edge Size
        self.order = None         # loft: curve keys in section order
        self.flips = ()           # loft: keys of sections reversed by the user
        self.skip = ()            # loft: keys of sections switched off
        self.winding = None       # face side chosen at Create
        self.edge_size = 0.0      # 0 = automatic
        self.auto_edge = False
        self.maybe_auto = False   # edge_size may be an automatic one that 0.1.0 saved
        self.join = -1.0          # < 0 = automatic
        self.smooth = 1.0
        self.closed = False
        self.flip = False
        self.twist = 0.0          # radians, loft and sweep
        self.by_name = False      # loft: section order by curve name instead of position
        self.counts = None        # kept while only curve shapes change
        self.links = None         # [(curve key, node, node, end, end)], kept like the counts
        self.node_at = None       # node positions of the last build
        self.__dict__.update(kw)


class Result:
    def __init__(self):
        self.verts = []
        self.faces = []
        self.warnings = []
        self.kind = ""
        self.patches = 0
        self.counts = {}
        self.links = self.node_at = None
        self.order = []
        self.loops = None
        self.winding = False
        self.cyclic_sections = False
        self.touches = []

    def add(self, pts):
        start = len(self.verts)
        self.verts.extend(np.asarray(pts))
        return np.arange(start, start + len(pts))


def _segments(length, edge, warn):
    n = int(round(length / edge))
    if n > MAX_SEGMENTS:
        warn.append("segment count clamped to %d" % MAX_SEGMENTS)
    return min(max(n, 1), MAX_SEGMENTS)


def _along(length, edge, warn, auto, most):
    """Segments along a loft or sweep. Automatic density stays moderate however long the run is."""
    if auto:
        return min(max(int(round(length / edge)), 1), most)
    return _segments(length, edge, warn)


def _automatic(s, longest, rel):
    """True if the edge size is ours to choose. 0.1.0 saved the automatic size as if the user had typed it."""
    if not s.auto_edge and s.maybe_auto and math.isclose(s.edge_size, longest * rel, rel_tol=1e-4):
        s.auto_edge = True
    if s.auto_edge:
        s.edge_size = longest * rel
    return s.auto_edge


def _raised(out, u, M, cap):
    if u and M > u:
        why = "caps need at least 8 around, in multiples of 4" if cap != "NONE" else "closed curves need at least 8 around"
        out.warnings.append("U raised to %d: %s" % (M, why))


def build(curves, s):
    out = Result()
    good = []
    for c in curves:
        if len(c.pts) < 2 or c.length <= 0:
            out.warnings.append("%s: zero length, skipped" % c.name)
        else:
            good.append(c)
    if not good:
        raise Refusal("No usable curve")
    lengths = [c.length for c in good]
    s.auto_edge = s.edge_size <= 0
    _automatic(s, max(lengths), EDGE_REL)
    if s.join < 0:
        s.join = min(lengths) * JOIN_REL
        auto_join = True
    else:
        auto_join = False
    _drop_duplicates(good, out, s)

    mode = s.built or s.mode
    open_curves = [c for c in good if not c.cyclic]
    cyclic = [c for c in good if c.cyclic]
    out.touches = touch.find(open_curves, s.join)
    edges = nodes = None
    linked = _linked(open_curves, s) if mode == "PATCH" else None
    if linked:
        edges, nodes = linked
    elif open_curves and mode != "LOFT":
        edges, nodes = graph.build(open_curves, s.join)
        used = [n for e in edges for n in (e.a, e.b)]
        if auto_join and not cyclic:
            dangling = any(used.count(n) < 2 for n in used)
            tol = _loop_tolerance(open_curves, min(lengths), s.join) if dangling else None
            if tol:
                s.join = tol
                edges, nodes = graph.build(open_curves, s.join)
    if mode == "AUTO":
        touching = False
        if edges:
            used = [n for e in edges for n in (e.a, e.b)]
            touching = len(used) != len(set(used))
        mode = "PATCH" if touching and not _is_strip(open_curves, s.join) else "LOFT"

    if mode == "PATCH":
        if cyclic:
            raise Refusal("Closed curves can only be loft sections: %s" % ", ".join(c.name for c in cyclic))
        try:
            _patch(out, edges, nodes, s)
        except Refusal as error:
            raise Refusal(str(error) + _touch_hint(out.touches))
        if not out.faces:
            raise Refusal("No patch can be built from: %s" % ", ".join(c.name for c in open_curves))
        if out.touches:
            out.warnings.append(_touch_hint(out.touches).strip(". "))
        if edges:
            out.links = [(e.curve.key, e.a, e.b, e.curve.pts[0].tolist(), e.curve.pts[-1].tolist()) for e in edges]
            out.node_at = [n.tolist() for n in nodes]
    else:
        if cyclic and open_curves:
            raise Refusal("A loft needs all sections open or all closed, got %d closed and %d open"
                          % (len(cyclic), len(open_curves)))
        sections = [c for c in good if c.key not in s.skip]
        if len(sections) < 2:
            raise Refusal("Only one usable curve (%s): select at least two" % good[0].name)
        if s.mode == "AUTO" and not s.built and not cyclic:
            try:
                _must_be_sections(sections)
            except Refusal as error:
                raise Refusal(str(error) + _touch_hint(out.touches))
        _loft(out, sections, s)
    return _finish(out, s)


def _finish(out, s):
    out.verts = np.array(out.verts)
    out.faces = np.array(out.faces, dtype=np.int64)
    if len(out.verts) > MAX_VERTS:
        raise Refusal("%d vertices is over the limit of %d: raise Edge Size" % (len(out.verts), MAX_VERTS))
    _orient_outward(out, s)
    return out


def _grid_faces(out, ids):
    out.faces.extend(_quads(ids).reshape(-1, 4))


def _skin(out, P, cyclic, closed):
    """Quads over a (rows, columns, 3) lattice."""
    rows, cols = P.shape[:2]
    grid = out.add(P.reshape(-1, 3)).reshape(rows, cols)
    if cyclic:
        grid = np.concatenate([grid, grid[:, :1]], axis=1)
    if closed:
        grid = np.concatenate([grid, grid[:1]], axis=0)
    _grid_faces(out, grid)


def _closed_part(edges):
    """Numbers of the edges left after dropping, again and again, curves with a free end."""
    live = [i for i, e in enumerate(edges) if e.a != e.b]  # a stray curve closed on one corner is loose
    while live:
        inc = graph._incidence([edges[i] for i in live])
        keep = [i for i in live if all(len(inc.get(n, ())) > 1 for n in (edges[i].a, edges[i].b))]
        if len(keep) == len(live):
            break
        live = keep
    return live


def _single_face(edges):
    """The one outline the curves close, [(edge, start node)], or None. Loose curves are left out."""
    live = _closed_part(edges)
    part = [edges[i] for i in live]
    loop = graph.single_loop(part) if part else None
    if loop is None:
        return None
    if len(loop) <= 4:  # up to four sides: start at the lowest corner
        inc = graph._incidence(part)
        node = min(inc)
        edge, loop = inc[node][0], []
        for _ in part:
            loop.append((edge, node))
            node = part[edge].other(node)
            edge = next(i for i in inc[node] if i != edge)
    return [(live[i], node) for i, node in loop]


def _no_single_face(edges, nodes, s):
    if len(_closed_part(edges)) > 2:
        return "These curves make several patches: curve networks are in the full version"
    return _gap_message(edges, nodes, s)


def _natural(name):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def _touch_hint(touches):
    if not touches:
        return ""
    for curve, _end, target, _at in touches:
        if getattr(target, "tag", ("",))[0] != "NURBS":
            return ". %s: an end touches the middle of %s, Split at Touch is in the full version" % (curve.name, target.name)
    return (". %s: an end touches the middle of %s, a NURBS curve: convert the curve to Bezier or cut it by hand"
            % (touches[0][0].name, touches[0][2].name))


def _loop_tolerance(curves, shortest, base):
    """Smallest end tolerance, up to 35% of the shortest curve, at which rough strokes close into
    loops: every end has a partner in a tight cluster and at least three curves form the loop.
    None if they never do (loft sections, or gaps too large to guess)."""
    ends = np.array([p for c in curves for p in (c.pts[0], c.pts[-1])])
    if len(curves) < 3:
        return None
    d = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    far = d + np.diag(np.full(len(ends), np.inf))
    need = max(float(far.min(axis=1).max()) * 1.001, base)
    if need > max(base, shortest * LOOP_REL):
        return None
    labels = np.array(graph.cluster(ends, need))
    for k in range(labels.max() + 1):
        members = np.nonzero(labels == k)[0]
        if len(members) < 2 or d[np.ix_(members, members)].max() > need:
            return None
        if len(set(members // 2)) != len(members):
            return None
    edges = [graph.Edge(c, int(labels[2 * i]), int(labels[2 * i + 1])) for i, c in enumerate(curves)]
    loop = graph.single_loop(edges)
    if loop and len(loop) > 2:
        return need
    return None


def _must_be_sections(curves):
    """Sections of a loft run roughly side by side. Curves at right angles to each other that do
    not meet are a patch with gaps too large to guess: say so instead of lofting through them."""
    chords = np.array([c.pts[-1] - c.pts[0] for c in curves])
    chords /= np.maximum(np.linalg.norm(chords, axis=1, keepdims=True), 1e-30)
    order = loft.order([c.pts.mean(axis=0) for c in curves])
    if any(abs(float(chords[i] @ chords[j])) < 0.25 for i, j in zip(order, order[1:])):
        raise Refusal("Curve ends do not meet and the curves do not run side by side: "
                      "move the ends closer together")


def _is_strip(curves, tol):
    """Two curves whose ends are about as far apart as their middles are rails, not a closed lens."""
    if len(curves) != 2:
        return False
    a, b = (Side(c.pts, (), 2).points() for c in curves)
    if np.linalg.norm(a[0] - b[-1]) < np.linalg.norm(a[0] - b[0]):
        b = b[::-1]
    gap = max(np.linalg.norm(a[0] - b[0]), np.linalg.norm(a[-1] - b[-1]))
    return gap <= tol and gap > 0.25 * np.linalg.norm(a[1] - b[1])


def _linked(curves, s):
    """Connectivity remembered from Create, so that editing never breaks the surface apart.
    A corner is the mean of its curve ends; while the user pulls one end away it follows that end.
    None if the set of splines changed."""
    if not s.links or sorted(c.key for c in curves) != sorted(k for k, _, _, _, _ in s.links):
        return None
    by_key = {c.key: c for c in curves}
    at = np.array(s.node_at)
    scale = min(c.length for c in curves)
    edges, now, was = [], [[] for _ in at], [[] for _ in at]
    for key, a, b, was_a, was_b in s.links:
        c = by_key[key]
        first, last = c.pts[0], c.pts[-1]
        was_a, was_b = np.array(was_a), np.array(was_b)
        if (np.linalg.norm(first - was_b) + np.linalg.norm(last - was_a)
                < np.linalg.norm(first - was_a) + np.linalg.norm(last - was_b)):
            a, b, was_a, was_b = b, a, was_b, was_a  # the user switched the curve direction
        edges.append(graph.Edge(c, a, b))
        now[a].append(first)
        was[a].append(was_a)
        now[b].append(last)
        was[b].append(was_b)

    def spread(points):
        return max((float(np.linalg.norm(p - q)) for p in points for q in points), default=0.0)

    nodes = at.copy()
    for n, ends in enumerate(now):
        if not ends:
            continue
        deltas = [p - q for p, q in zip(ends, was[n])]
        moved = [d for d in deltas if np.linalg.norm(d) > scale * 1e-6]
        if not moved:
            continue
        apart = spread(ends)
        if apart > s.join and apart > spread(was[n]) + scale * 1e-6:
            nodes[n] += np.mean(moved, axis=0)
        else:
            nodes[n] = np.mean(ends, axis=0)
    return edges, nodes


def _drop_duplicates(curves, out, s):
    keep = []
    for c in curves:
        for k in keep:
            if (c.cyclic == k.cyclic and len(c.pts) == len(k.pts) and abs(c.length - k.length) <= s.join * 0.1
                    and min(np.abs(c.pts - k.pts).max(), np.abs(c.pts - k.pts[::-1]).max()) <= s.join * 0.1):
                out.warnings.append("%s: duplicate of %s, skipped" % (c.name, k.name))
                break
        else:
            keep.append(c)
    curves[:] = keep


def _orient_outward(out, s):
    """Deterministic face side, independent of selection order and curve direction. Decided once
    and then kept, so that dragging a curve never turns the surface inside out."""
    winding = s.winding
    if winding is None:
        v = out.verts - out.verts.mean(axis=0)
        q = v[out.faces]
        normals = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]) * 0.5
        total = normals.sum(axis=0)
        area = np.linalg.norm(normals, axis=1).sum()
        winding = False
        if out.kind == "LOFT" and out.cyclic_sections:
            pass
        elif np.linalg.norm(total) < 0.02 * area:
            winding = float(np.einsum("ij,ij->", q.mean(axis=1), normals)) < 0
        else:
            for value in (total[2], -total[1], total[0]):
                if abs(value) > 0.02 * area:
                    winding = bool(value < 0)
                    break
    out.winding = winding
    if winding != s.flip:
        # a triangle repeats its last corner: that must stay true after reversing
        tri = out.faces[:, 2] == out.faces[:, 3]
        order = np.where(tri[:, None], np.array([2, 1, 0, 0]), np.array([3, 2, 1, 0]))
        out.faces = np.take_along_axis(out.faces, order, axis=1)


def _quads(grid):
    return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], axis=2)


def _joined(edge, nodes):
    """Curve points shifted linearly along arc length so both ends land on their nodes (a -> b)."""
    p = edge.curve.pts
    s = arclen(p)
    w = (s / s[-1])[:, None]
    return p + (1 - w) * (nodes[edge.a] - p[0]) + w * (nodes[edge.b] - p[-1])


def _merge_sides(chains):
    """While a face has more than 4 sides, merge the two with the smoothest junction."""
    def turn(k):
        a, b = chains[k]["pts"], chains[(k + 1) % len(chains)]["pts"]
        d1 = Side(a).end_derivative(1)
        d2 = Side(b).end_derivative(0)
        return np.arccos(np.clip(np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-30), -1, 1))

    while len(chains) > 4:
        k = min(range(len(chains)), key=turn)
        j = (k + 1) % len(chains)
        a, b = chains[k], chains[j]
        hard = list(a["hard"])
        if np.degrees(turn(k)) > 30:
            hard.append(len(a["pts"]) - 1)
        hard += [h + len(a["pts"]) - 1 for h in b["hard"]]
        chains[k] = {"pts": np.vstack([a["pts"], b["pts"][1:]]), "hard": hard, "start": a["start"],
                     "end": b["end"], "parts": a["parts"] + b["parts"]}
        chains.pop(j)


def _chain(edges, nodes, i, start):
    e = edges[i]
    p = _joined(e, nodes)
    hard = list(e.curve.hard)
    if start != e.a:
        p = p[::-1]
        hard = [len(p) - 1 - h for h in hard]
    part = {"edge": i, "pts": p, "hard": hard, "start": start, "end": e.other(start)}
    return {"pts": p, "hard": hard, "start": start, "end": part["end"], "parts": [part]}


def _match_counts(faces, count, length):
    """Raise segment counts until opposite sides of every patch agree (all three sides of a
    triangle, and even there). A side in pieces counts as the sum of its curves."""
    def total(side):
        return sum(count[p["edge"]] for p in side["parts"])

    def grow(side):
        i = max((p["edge"] for p in side["parts"]), key=lambda i: length[i] / count[i])
        count[i] += 1
        if count[i] > MAX_SEGMENTS:
            raise Refusal("The sides cannot get matching densities: raise Edge Size")

    changed = True
    while changed:
        changed = False
        for f in faces:
            pairs = ((0, 2), (1, 3)) if len(f) == 4 else ((0, 1), (1, 2), (2, 0)) if len(f) == 3 else ()
            for a, b in pairs:
                while total(f[a]) != total(f[b]):
                    grow(f[a] if total(f[a]) < total(f[b]) else f[b])
                    changed = True
            if len(f) == 3 and total(f[0]) % 2:
                for side in f:
                    grow(side)
                changed = True


def _patch(out, edges, nodes, s):
    if not edges:
        raise Refusal("Nothing forms a patch")
    loop = _single_face(edges)
    if loop is None:
        if len(edges) == 2:
            _loft(out, [e.curve for e in edges], s)
            return
        raise Refusal(_no_single_face(edges, nodes, s))
    faces = [[_chain(edges, nodes, i, n) for i, n in loop]]
    used = {i for i, _ in loop}
    skipped = [e.curve.name for i, e in enumerate(edges) if i not in used]
    if skipped:
        out.warnings.append("not part of any patch, skipped: " + ", ".join(skipped))
    for f in faces:
        _merge_sides(f)

    if len(faces) == 1 and len(faces[0]) == 2:
        out.warnings.append("triangles at the two tips")
        _two_curves(out, faces[0], s)
        return

    length, count = {}, {}
    for f in faces:
        for side in f:
            for p in side["parts"]:
                i = p["edge"]
                length[i] = arclen(p["pts"])[-1]
                count[i] = _segments(length[i], s.edge_size, out.warnings)
    stored = s.counts and "M" not in s.counts and "two" not in s.counts and {k[0]: n for k, n in s.counts.items()}
    three = len(faces) == 1 and len(faces[0]) == 3
    if stored and set(count) <= set(stored):
        count = {i: stored[i] for i in count}  # still matched below: sides in pieces can regroup
    else:
        if len(faces) == 1 and len(faces[0]) >= 3:
            # one count for all three sides of a triangle, and it has to be even
            for pair, want in ((((0, 1, 2), s.u + s.u % 2),) if three else (((0, 2), s.u), ((1, 3), s.v))):
                for side in (faces[0][k] for k in pair if want):
                    parts = [p["edge"] for p in side["parts"]]
                    share = np.array([length[i] for i in parts]) / sum(length[i] for i in parts) * want
                    for i, n in zip(parts, np.maximum(np.floor(share), 1).astype(int)):
                        count[i] = int(n)
                    while sum(count[i] for i in parts) < want:
                        count[max(parts, key=lambda i: length[i] / count[i])] += 1
    _match_counts(faces, count, length)
    if three and s.u and sum(count[p["edge"]] for p in faces[0][0]["parts"]) == s.u + s.u % 2:
        out.warnings.append("3-sided patch: U sets all three sides")
    out.counts = {(i,): n for i, n in count.items()}
    total = sum(sum(count[p["edge"]] for p in f[0]["parts"]) * sum(count[p["edge"]] for p in f[1]["parts"])
                for f in faces)
    if total > MAX_VERTS:
        raise Refusal("About %d vertices is over the limit of %d: raise Edge Size" % (total, MAX_VERTS))

    node_ids, edge_ids = {}, {}

    def node_vertex(n):
        if n not in node_ids:
            node_ids[n] = out.add(nodes[n][None])[0]
        return node_ids[n]

    def part_vertices(p):
        i = p["edge"]
        if i not in edge_ids:
            pts = Side(p["pts"], p["hard"], count[i]).points()
            ids = np.concatenate([[node_vertex(p["start"])], out.add(pts[1:-1]), [node_vertex(p["end"])]])
            edge_ids[i] = (ids.astype(int), p["start"])
        ids, start = edge_ids[i]
        return ids if start == p["start"] else ids[::-1]

    def side_vertices(side):
        runs = [part_vertices(p) for p in side["parts"]]
        return np.concatenate([runs[0]] + [r[1:] for r in runs[1:]])

    def pts_of(ids):
        return np.array([out.verts[i] for i in ids])

    tangents = _shared_tangents(faces) if s.smooth > 0 else None
    for f_index, f in enumerate(faces):
        ids = [side_vertices(side) for side in f]
        if len(f) == 4:
            B, R, T, L = ids[0], ids[1], ids[2][::-1], ids[3][::-1]
            pB, pT, pL, pR = pts_of(B), pts_of(T), pts_of(L), pts_of(R)
            P = coons.bilinear(pB, pT, pL, pR)
            if s.smooth > 0:
                H = coons.hermite(pB, pT, pL, pR, tangents[f_index])
                P = P + s.smooth * (H - P)
            m, n = P.shape[0] - 1, P.shape[1] - 1
            grid = np.empty((m + 1, n + 1), dtype=int)
            grid[0], grid[-1], grid[:, 0], grid[:, -1] = B, T, L, R
            grid[1:-1, 1:-1] = out.add(P[1:-1, 1:-1].reshape(-1, 3)).reshape(m - 1, n - 1)
            _grid_faces(out, grid)
            if _folds(P):
                out.warnings.append("surface folds: add a curve across the concave area")
            out.patches += 1
        elif len(f) == 3:
            _three(out, f, ids)
            out.patches += 1
        else:
            out.warnings.append("2-sided face inside a network skipped")
    out.kind = "PATCH"


def _folds(P):
    """True if some quad of the grid faces against the patch as a whole."""
    n = np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]).reshape(-1, 3)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(length, 1e-30)
    mean = (n * length).sum(axis=0) / max(float(length.sum()), 1e-30)
    if np.linalg.norm(mean) < 0.5:
        return False  # strongly curved: no useful mean direction
    return bool((n @ (mean / np.linalg.norm(mean))).min() < -0.1)


def _shared_tangents(faces):
    """Corner cross tangents of a 4-sided face."""
    data = []
    for f in faces:
        if len(f) != 4:
            data.append(None)
            continue
        o = [Side(side["pts"], side["hard"], 2) for side in f]
        # loop order: 0 bottom (u up), 1 right (v up), 2 top (u down), 3 left (v down)
        d = {
            "L0": -o[3].end_derivative(1), "L1": -o[3].end_derivative(0),
            "R0": o[1].end_derivative(0), "R1": o[1].end_derivative(1),
            "B0": o[0].end_derivative(0), "B1": o[0].end_derivative(1),
            "T0": -o[2].end_derivative(1), "T1": -o[2].end_derivative(0),
        }
        data.append(d)
    return data


def _three(out, f, ids):
    """Three quad patches around one valence-3 vertex, sampled on a barycentric Coons patch."""
    n = len(ids[0]) - 1
    o = [Side(side["pts"], side["hard"], n) for side in f]
    k = n // 2
    C = np.eye(3)
    mid = [(C[0] + C[1]) / 2, (C[1] + C[2]) / 2, (C[2] + C[0]) / 2]
    centre = np.full(3, 1.0 / 3.0)
    t = np.linspace(0, 1, k + 1)
    u, v = t[None, :, None], t[:, None, None]
    centre_id = out.add(coons.triangle(o, centre[None]))[0]
    spokes = []
    for a in range(3):
        bary = (1 - t)[1:-1, None] * mid[a] + t[1:-1, None] * centre
        inner = out.add(coons.triangle(o, bary)) if k > 1 else []
        spokes.append(np.concatenate([[ids[a][k]], inner, [centre_id]]).astype(int))
    for c in range(3):
        prev = (c + 2) % 3
        grid = np.empty((k + 1, k + 1), dtype=int)
        grid[0] = ids[c][:k + 1]                # corner -> mid of next side
        grid[:, 0] = ids[prev][k:][::-1]        # corner -> mid of previous side
        grid[-1] = spokes[prev]                 # mid previous -> centre
        grid[:, -1] = spokes[c]                 # mid next -> centre
        if k > 1:
            bary = ((1 - u) * (1 - v) * C[c] + u * (1 - v) * mid[c]
                    + (1 - u) * v * mid[prev] + u * v * centre)
            inner = out.add(coons.triangle(o, bary[1:-1, 1:-1].reshape(-1, 3)))
            grid[1:-1, 1:-1] = inner.reshape(k - 1, k - 1)
        _grid_faces(out, grid)


def _two_curves(out, sides, s):
    """Two curves sharing both ends: a two-section loft with triangle fans at the tips."""
    # 0.1.0 ignored U and V here and saved no counts: such a surface keeps its mesh until a density is changed
    old = s.counts == {}
    out.counts = {} if old else {"two": 1}
    M = (not old and s.u) or max(_segments(arclen(c["pts"])[-1], s.edge_size, out.warnings) for c in sides)
    M = max(M, 2)
    a = Side(sides[0]["pts"], sides[0]["hard"], M).points()
    b = Side(sides[1]["pts"][::-1], (), M).points()
    width = np.linalg.norm(a - b, axis=1).max()
    V = (not old and s.v) or _segments(width, s.edge_size, out.warnings)
    w = np.linspace(0, 1, V + 1)[:, None, None]
    P = (1 - w) * a[None] + w * b[None]
    tips = out.add(np.stack([a[0], a[-1]]))
    inner = out.add(P[:, 1:-1].reshape(-1, 3)).reshape(V + 1, M - 1)
    if M > 2:
        _grid_faces(out, inner)
    for i in range(V):
        out.faces.append(np.array([tips[0], inner[i, 0], inner[i + 1, 0], inner[i + 1, 0]]))
        out.faces.append(np.array([inner[i, -1], tips[1], inner[i + 1, -1], inner[i + 1, -1]]))
    out.kind = "PATCH"
    out.patches = 1


def _gap_message(edges, nodes, s):
    ends = np.array([p for e in edges for p in (e.curve.pts[0], e.curve.pts[-1])])
    d = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    np.fill_diagonal(d, np.inf)
    far = d.min(axis=1)
    open_gaps = far[far > s.join]
    if len(open_gaps):
        return ("Curve ends do not meet: the smallest gap is %.4g, Join Distance is %.4g"
                % (open_gaps.min(), s.join))
    return "Nothing forms a patch of 2, 3 or 4 sides"


def _loft(out, curves, s):
    out.kind = "LOFT"
    out.cyclic_sections = curves[0].cyclic
    by_key = {c.key: c for c in curves}
    if s.order and set(by_key) <= set(s.order):
        ordered = [by_key[k] for k in s.order if k in by_key]
    elif s.by_name:
        ordered = sorted(curves, key=lambda c: _natural(c.name))
    else:
        ordered = [curves[i] for i in loft.order([c.pts.mean(axis=0) for c in curves])]
    out.order = [c.key for c in ordered]
    cyclic = out.cyclic_sections
    longest = max(c.length for c in ordered)
    _automatic(s, longest, LOFT_EDGE_REL)  # finer than a patch: sections are often far apart along the loft
    M = _segments(longest, s.edge_size, out.warnings)
    if s.u:
        M = s.u
    cyclic_min = 8 if cyclic else 1
    spans = len(ordered) if s.closed else len(ordered) - 1
    kept = s.counts if s.counts and "M" in s.counts and len(s.counts["segs"]) == spans else None
    if kept and kept["M"] < cyclic_min:
        kept = None
    if kept:
        M = kept["M"]
    else:
        M = max(M, cyclic_min)
    S = loft.sections(ordered, M if cyclic else M + 1, [c.key in s.flips for c in ordered])
    if kept:
        segs = kept["segs"]
    else:
        segs = [s.v or _along(float(np.linalg.norm(S[(i + 1) % len(S)] - S[i], axis=1).mean()),
                              s.edge_size, out.warnings, s.auto_edge, 64) for i in range(spans)]
    out.counts = {"M": M, "segs": segs}
    _raised(out, s.u, M, "NONE")
    total = (sum(segs) + 1) * (M + 1)
    if total > MAX_VERTS:
        raise Refusal("%d vertices is over the limit of %d: raise Edge Size" % (total, MAX_VERTS))
    if s.twist and cyclic:  # each section starts a little further round
        turns = s.twist / (2 * np.pi)
        steps = len(S) - 1
        if s.closed:  # the last span has to meet the first section: whole turns only
            turns, steps = round(turns), len(S)
        for i in range(1, len(S)):
            S[i] = np.roll(S[i], -int(round(turns * M * i / steps)), axis=0)
    _skin(out, loft.across(S, segs, s.smooth, s.closed), cyclic, s.closed)
