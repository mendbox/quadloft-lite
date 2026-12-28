# SPDX-License-Identifier: GPL-3.0-or-later
"""Spline data -> dense polyline. Pure numpy, no bpy."""
import numpy as np

from .const import BEZIER_STEPS, HARD_ANGLE


class Curve:
    """One spline as a dense polyline in world space."""

    def __init__(self, pts, cyclic=False, hard=(), name="", key=None):
        self.pts = np.asarray(pts, dtype=float)
        self.cyclic = cyclic
        self.hard = tuple(int(i) for i in hard)
        self.name = name
        self.key = key
        self.points = ()  # control points that lie on the curve

    def closed_pts(self):
        return np.vstack([self.pts, self.pts[:1]]) if self.cyclic else self.pts

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.closed_pts(), axis=0), axis=1).sum())


def _turn_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def bezier(co, left, right, cyclic, steps=BEZIER_STEPS):
    n = len(co)
    segs = n if cyclic else n - 1
    t = np.linspace(0.0, 1.0, steps + 1)[:-1, None]
    s = 1.0 - t
    out = []
    for i in range(segs):
        j = (i + 1) % n
        out.append(s ** 3 * co[i] + 3 * s * s * t * right[i] + 3 * s * t * t * left[j] + t ** 3 * co[j])
    if not cyclic:
        out.append(co[-1:])
    pts = np.vstack(out)
    hard = []
    for i in range(n):
        if not cyclic and (i == 0 or i == n - 1):
            continue
        if _turn_deg(co[i] - left[i], right[i] - co[i]) > HARD_ANGLE:
            hard.append(i * steps)
    return pts, hard


def poly(co, cyclic):
    n = len(co)
    hard = []
    for i in range(n):
        if not cyclic and (i == 0 or i == n - 1):
            continue
        if _turn_deg(co[i] - co[i - 1], co[(i + 1) % n] - co[i]) > HARD_ANGLE:
            hard.append(i)
    return co.copy(), hard


def nurbs_knots(pnts, order, cyclic, endpoint, bezier_knots):
    """Knot vector with the same rules as Blender's legacy curves."""
    repeat_inner = order - 1 if bezier_knots else 1
    if endpoint:
        head = order - (1 if cyclic else 0)
    else:
        head = min(2, repeat_inner) if bezier_knots else 1
    tail = 2 * order - 1 if cyclic else (order if endpoint else 0)
    count = pnts + order + (order - 1 if cyclic else 0)
    knots = np.zeros(count)
    r, current = head, 0.0
    offset = 1 if (endpoint and cyclic) else 0
    if offset:
        current = 1.0
    for i in range(offset, count - tail):
        knots[i] = current
        r -= 1
        if r == 0:
            current += 1.0
            r = repeat_inner
    start = count - tail
    for i in range(tail):
        knots[start + i] = current + (knots[i] - knots[0])
    return knots


def nurbs(co, weights, order, cyclic, endpoint, bezier_knots, steps=BEZIER_STEPS):
    pnts = len(co)
    order = min(order, pnts)
    if order < 2 or np.any(weights <= 0.0):
        return None, ()
    knots = nurbs_knots(pnts, order, cyclic, endpoint, bezier_knots)
    if cyclic:
        idx = np.arange(pnts + order - 1) % pnts
        co, weights = co[idx], weights[idx]
    m = len(co)
    p = order - 1
    lo, hi = knots[p], knots[m]
    segs = max(pnts if cyclic else pnts - 1, 1)
    t = np.linspace(lo, hi, segs * steps + 1)
    # Cox-de Boor, only the `order` basis functions that are not zero at each parameter.
    last = int(np.nonzero(knots[:m] < hi)[0][-1])
    span = np.clip(np.searchsorted(knots, t, side="right") - 1, p, m - 1)
    span[t >= hi] = last
    N = np.zeros((len(t), order))
    N[:, 0] = 1.0
    left, right = np.zeros((len(t), order)), np.zeros((len(t), order))
    for j in range(1, order):
        left[:, j] = t - knots[span + 1 - j]
        right[:, j] = knots[span + j] - t
        saved = np.zeros(len(t))
        for r in range(j):
            den = right[:, r + 1] + left[:, j - r]
            temp = np.where(den > 0, N[:, r] / np.where(den > 0, den, 1.0), 0.0)
            N[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        N[:, j] = saved
    index = span[:, None] - p + np.arange(order)[None, :]
    Nw = N * weights[index]
    pts = np.einsum("so,sok->sk", Nw, co[index]) / Nw.sum(axis=1, keepdims=True)
    if cyclic:
        pts = pts[:-1]
    return pts, ()
