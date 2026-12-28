# SPDX-License-Identifier: GPL-3.0-or-later
"""Section order, direction/start alignment and interpolation across sections."""
import numpy as np

from .resample import Side, resample_loop

FINE = 16
SAMPLES = 2048  # start positions tried around a closed section: at least this many


def order(centroids):
    """Nearest-neighbour chain from one of the two centroids that are farthest apart."""
    c = np.asarray(centroids)
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    start = min((int(i), int(j)), key=lambda k: (round(c[k][2], 6), round(c[k][1], 6), round(c[k][0], 6)))
    chain = [start]
    left = set(range(len(c))) - {start}
    while left:
        nxt = min(left, key=lambda k: d[chain[-1], k])
        chain.append(nxt)
        left.remove(nxt)
    return chain


def _newell(loop):
    return np.cross(loop, np.roll(loop, -1, axis=0)).sum(axis=0)


def sections(curves, M, flips=()):
    """curves already in loft order. Returns (k, M, 3), aligned section to section."""
    cyclic = curves[0].cyclic
    if not cyclic:
        out = []
        for c in curves:
            p = Side(c.pts, c.hard, M - 1).points()
            if out:
                prev = out[-1] - out[-1].mean(axis=0)
                q = p - p.mean(axis=0)
                if ((q[::-1] - prev) ** 2).sum() < ((q - prev) ** 2).sum():
                    p = p[::-1]
            out.append(p)
        return _reverse(np.stack(out), flips, np.arange(M)[::-1])

    counts = {len(c.hard) for c in curves}
    use_hard = len(counts) == 1 and next(iter(counts)) > 0
    out = []
    for c in curves:
        prev = out[-1] - out[-1].mean(axis=0) if out else None
        if use_hard:
            cands = []
            for h in c.hard:
                for sign in (1, -1):
                    n = len(c.pts)
                    idx = (h + sign * np.arange(n)) % n
                    hard = sorted((sign * (x - h)) % n for x in c.hard if x != h)
                    cands.append(resample_loop(c.pts[idx], hard, M))
            cands = np.stack(cands)
            if out:
                rel = cands - cands.mean(axis=1, keepdims=True)
                out.append(cands[int(np.argmin(((rel - prev) ** 2).sum(axis=(1, 2))))].copy())
            else:
                out.append(cands[0].copy())
        else:
            step = max(FINE, SAMPLES // M)
            fine = resample_loop(c.pts, (), M * step)
            out.append(_best_start(fine, prev, M, step) if out else fine[::step].copy())
    out = np.stack(out)
    # outward normals: the loop runs counter-clockwise around the loft axis
    axis = out[1].mean(axis=0) - out[0].mean(axis=0)
    if np.dot(_newell(out[0] - out[0].mean(axis=0)), axis) < 0:
        out = out[:, (-np.arange(M)) % M]
    return _reverse(out, flips, (-np.arange(M)) % M)


def _reverse(S, flips, index):
    """User-reversed sections, applied after alignment so the next ones are not dragged along."""
    for i, flip in enumerate(flips):
        if flip:
            S[i] = S[i][index]
    return S


def _best_start(fine, prev, M, step):
    """The M points of `fine` (every step-th, either direction, any start) closest to `prev` once
    both are centred. All M * step * 2 candidates are scored at once by circular correlation."""
    N = M * step
    centred = fine - fine.mean(axis=0)
    spread = np.zeros(N)
    spread[::step] = 1.0
    comb = np.zeros((N, 3))
    comb[::step] = prev
    F, G = np.fft.rfft(centred, axis=0), np.fft.rfft(comb, axis=0)
    forward = np.fft.irfft(F * np.conj(G), N, axis=0).sum(axis=1)
    backward = np.fft.irfft(F * G, N, axis=0).sum(axis=1)
    norms = np.array([((q - q.mean(axis=0)) ** 2).sum() for q in (centred[r::step] for r in range(step))])
    score = np.tile(norms, M) - 2 * np.concatenate([forward, backward]).reshape(2, N)
    best = int(np.argmin(np.round(score.ravel(), 9)))
    start, sign = best % N, 1 if best < N else -1
    return fine[(start + sign * step * np.arange(M)) % N]


def across(S, segs, smooth, closed=False):
    """S: (k, M, 3). segs: segments per span. Returns (rows, M, 3) through every section."""
    k = len(S)
    if closed:
        P = np.concatenate([S[-1:], S, S[:2]])
    else:
        P = np.concatenate([2 * S[:1] - S[1:2], S, 2 * S[-1:] - S[-2:-1]])
    spans = k if closed else k - 1
    rows = []
    for i in range(spans):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        t = (np.arange(segs[i]) / segs[i])[:, None, None]
        line = p1 + t * (p2 - p1)
        if smooth > 0:
            row = _catmull(p0, p1, p2, p3, t)
            line = line + smooth * (row - line)
        rows.append(line)
    if not closed:
        rows.append(S[-1:])
    return np.concatenate(rows)


def _catmull(p0, p1, p2, p3, t):
    """Centripetal Catmull-Rom, one curve per column."""
    def knot(a, b):
        return np.maximum(np.sqrt(np.linalg.norm(b - a, axis=-1, keepdims=True)), 1e-9)

    t1 = knot(p0, p1)
    t2 = t1 + knot(p1, p2)
    t3 = t2 + knot(p2, p3)
    u = t1 + t * (t2 - t1)
    a1 = (t1 - u) / t1 * p0 + u / t1 * p1
    a2 = (t2 - u) / (t2 - t1) * p1 + (u - t1) / (t2 - t1) * p2
    a3 = (t3 - u) / (t3 - t2) * p2 + (u - t2) / (t3 - t2) * p3
    b1 = (t2 - u) / t2 * a1 + u / t2 * a2
    b2 = (t3 - u) / (t3 - t1) * a2 + (u - t1) / (t3 - t1) * a3
    return (t2 - u) / (t2 - t1) * b1 + (u - t1) / (t2 - t1) * b2
