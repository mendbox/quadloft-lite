# SPDX-License-Identifier: GPL-3.0-or-later
"""Endpoint graph: which curves meet and whether they close one outline."""
import numpy as np


class Edge:
    def __init__(self, curve, a, b):
        self.curve = curve
        self.a = a
        self.b = b

    def other(self, node):
        return self.b if node == self.a else self.a


def cluster(points, tol):
    """Single-link clustering. Returns a label per point."""
    n = len(points)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    for i, j in zip(*np.nonzero(np.triu(d <= tol, 1))):
        parent[find(int(i))] = find(int(j))
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(n)]


def build(curves, tol):
    """curves: open curves. Returns (edges, node positions)."""
    ends = np.array([p for c in curves for p in (c.pts[0], c.pts[-1])])
    labels = cluster(ends, tol)
    nodes = np.array([ends[[i for i, l in enumerate(labels) if l == k]].mean(axis=0)
                      for k in range(max(labels) + 1)])
    edges = [Edge(c, labels[2 * i], labels[2 * i + 1]) for i, c in enumerate(curves)]
    return edges, nodes


def _incidence(edges):
    inc = {}
    for i, e in enumerate(edges):
        if e.a != e.b:
            inc.setdefault(e.a, []).append(i)
            inc.setdefault(e.b, []).append(i)
    return inc


def single_loop(edges):
    """The whole selection as one ordered loop [(edge, start node)], or None."""
    inc = _incidence(edges)
    if len(inc) != len(edges) or any(len(v) != 2 for v in inc.values()):
        return None
    node, edge = edges[0].a, 0
    loop = []
    for _ in edges:
        loop.append((edge, node))
        node = edges[edge].other(node)
        edge = next(i for i in inc[node] if i != edge)
    return loop if len({i for i, _ in loop}) == len(edges) else None
