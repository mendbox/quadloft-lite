# SPDX-License-Identifier: GPL-3.0-or-later
"""An end of one curve lies on the middle of another: detection only."""
import numpy as np

from .resample import arclen


def find(curves, tol):
    """[(curve, end 0/1, target, arc length on target)] for open curves."""
    ends = [(c, k, c.pts[0 if k == 0 else -1]) for c in curves for k in (0, 1)]
    out = []
    for c, k, p in ends:
        if any(np.linalg.norm(p - q) <= tol for d, j, q in ends if d is not c or j != k):
            continue  # meets another end: a normal corner
        best = None
        for t in curves:
            if t is c:
                continue
            A, D = t.pts[:-1], np.diff(t.pts, axis=0)
            f = np.clip(((p - A) * D).sum(axis=1) / np.maximum((D * D).sum(axis=1), 1e-30), 0, 1)
            dist = np.linalg.norm(A + f[:, None] * D - p, axis=1)
            i = int(np.argmin(dist))
            if dist[i] <= tol and (best is None or dist[i] < best[0]):
                s = arclen(t.pts)
                at = float(s[i] + f[i] * (s[i + 1] - s[i]))
                if tol < at < s[-1] - tol:
                    best = (dist[i], t, at)
        if best:
            out.append((c, k, best[1], best[2]))
    return out
