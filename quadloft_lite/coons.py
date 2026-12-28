# SPDX-License-Identifier: GPL-3.0-or-later
"""Coons patches: bilinear, cubic Hermite blend, and the three-sided (barycentric) form."""
import numpy as np


def bilinear(B, T, L, R):
    """B, T: (n+1, 3) bottom and top. L, R: (m+1, 3) left and right. Returns (m+1, n+1, 3)."""
    n, m = len(B) - 1, len(L) - 1
    u = np.linspace(0, 1, n + 1)[None, :, None]
    v = np.linspace(0, 1, m + 1)[:, None, None]
    return ((1 - v) * B[None] + v * T[None] + (1 - u) * L[:, None] + u * R[:, None]
            - ((1 - u) * (1 - v) * B[0] + u * (1 - v) * B[-1] + (1 - u) * v * T[0] + u * v * T[-1]))


def _hermite(t):
    return np.stack([2 * t ** 3 - 3 * t ** 2 + 1, -2 * t ** 3 + 3 * t ** 2,
                     t ** 3 - 2 * t ** 2 + t, t ** 3 - t ** 2], axis=-1)


def hermite(B, T, L, R, d):
    """d: cross tangents at the corners, keys 'L0' 'L1' 'R0' 'R1' (dP/dv on the v=0/1 ends of
    L and R) and 'B0' 'B1' 'T0' 'T1' (dP/du on the u=0/1 ends of B and T). Zero twist."""
    n, m = len(B) - 1, len(L) - 1
    u = np.linspace(0, 1, n + 1)
    v = np.linspace(0, 1, m + 1)
    Hu, Hv = _hermite(u), _hermite(v)
    lin = lambda t, a, b: (1 - t)[:, None] * a + t[:, None] * b
    # curves in u: bottom, top, and their cross tangents
    Cv = np.stack([B, T, lin(u, d["L0"], d["R0"]), lin(u, d["L1"], d["R1"])])
    Cu = np.stack([L, R, lin(v, d["B0"], d["T0"]), lin(v, d["B1"], d["T1"])])
    z = np.zeros(3)
    M = np.array([[B[0], T[0], d["L0"], d["L1"]],
                  [B[-1], T[-1], d["R0"], d["R1"]],
                  [d["B0"], d["T0"], z, z],
                  [d["B1"], d["T1"], z, z]])
    return (np.einsum("vk,kuc->vuc", Hv, Cv) + np.einsum("uk,kvc->vuc", Hu, Cu)
            - np.einsum("uk,vl,klc->vuc", Hu, Hv, M))


def triangle(sides, bary):
    """sides: callables a(t): C0->C1, b(t): C1->C2, c(t): C2->C0. bary: (k, 3) weights of C0, C1, C2.
    Boolean-sum barycentric Coons: exact on all three sides, linear for a straight triangle."""
    w0, w1, w2 = bary[:, 0], bary[:, 1], bary[:, 2]

    def frac(num, den):
        return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)

    e01, e12, e20 = sides
    c0, c1, c2 = e01(np.array(0.0)), e12(np.array(0.0)), e20(np.array(0.0))
    return ((1 - w2)[:, None] * e01(frac(w1, 1 - w2))
            + (1 - w0)[:, None] * e12(frac(w2, 1 - w0))
            + (1 - w1)[:, None] * e20(frac(w0, 1 - w1))
            - (w0[:, None] * c0 + w1[:, None] * c1 + w2[:, None] * c2))
