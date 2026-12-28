# SPDX-License-Identifier: GPL-3.0-or-later
"""Arc-length resampling that keeps a vertex on every hard point."""
import numpy as np


class Side:
    """A polyline parametrised by t in [0, 1], where t = i / n hits vertex i."""

    def __init__(self, pts, hard=(), n=1):
        self.pts = np.asarray(pts, dtype=float)
        self.s = arclen(self.pts)
        self.n = n
        self.knot_t, self.knot_s = _knots(self.s, hard, n)

    def __call__(self, t):
        s = np.interp(t, self.knot_t, self.knot_s)
        return np.stack([np.interp(s, self.s, self.pts[:, k]) for k in range(3)], axis=-1)

    def points(self):
        out = self(np.linspace(0.0, 1.0, self.n + 1))
        out[0], out[-1] = self.pts[0], self.pts[-1]
        return out

    def end_derivative(self, end):
        """dP/dt at t = 0 or 1, measured over a short chord so noisy strokes do not bulge."""
        total = self.s[-1]
        h = min(total * 0.04, total)
        a, b = (0.0, h) if end == 0 else (total - h, total)
        pa = np.array([np.interp(a, self.s, self.pts[:, k]) for k in range(3)])
        pb = np.array([np.interp(b, self.s, self.pts[:, k]) for k in range(3)])
        d = pb - pa
        norm = np.linalg.norm(d)
        return d / norm * total if norm > 0 else d


def arclen(pts):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def _knots(s, hard, n):
    """Spread n segments over the spans between hard points, at least one each."""
    total = s[-1]
    cuts = [0.0] + sorted(float(s[i]) for i in hard if 0 < i < len(s) - 1) + [total]
    spans = np.diff(cuts)
    if len(spans) > n:
        cuts = [0.0, total]
        spans = np.diff(cuts)
    ideal = spans / total * n if total > 0 else np.full(len(spans), n / len(spans))
    counts = np.maximum(1, np.floor(ideal).astype(int))
    while counts.sum() < n:
        counts[int(np.argmax(ideal - counts))] += 1
    while counts.sum() > n:
        over = np.where(counts > 1, counts - ideal, -np.inf)
        counts[int(np.argmax(over))] -= 1
    ts, ss = [0.0], [0.0]
    acc = 0
    for i, c in enumerate(counts):
        acc += c
        ts.append(acc / n)
        ss.append(cuts[i + 1])
    return np.array(ts), np.array(ss)


def resample_loop(pts, hard, n):
    """n points around a closed polyline (first point not repeated), starting at pts[0]."""
    closed = np.vstack([pts, pts[:1]])
    return Side(closed, hard, n).points()[:-1]
