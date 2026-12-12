from __future__ import annotations

import itertools
import math
from typing import List, Sequence, Tuple

Vec = Tuple[float, ...]


def normalize(points: Sequence[Sequence[float]], ideal: Sequence[float], nadir: Sequence[float]) -> List[Vec]:
    out = []
    for p in points:
        out.append(tuple((x - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
                         for x, lo, hi in zip(p, ideal, nadir)))
    return out


def hypervolume_2d(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    pts = sorted({(p[0], p[1]) for p in points if p[0] < ref[0] and p[1] < ref[1]})
    hv = 0.0
    best_y = ref[1]
    for x, y in pts:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hypervolume_3d(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    pts = [p for p in points if all(x < r for x, r in zip(p, ref))]
    if not pts:
        return 0.0
    zs = sorted({p[2] for p in pts})
    hv = 0.0
    for k, z in enumerate(zs):
        z_next = zs[k + 1] if k + 1 < len(zs) else ref[2]
        layer = [p for p in pts if p[2] <= z]
        hv += hypervolume_2d(layer, ref[:2]) * (z_next - z)
    return hv


def mean_pairwise_distance(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 2:
        return 0.0
    tot = 0.0
    cnt = 0
    for a, b in itertools.combinations(points, 2):
        tot += math.dist(a, b)
        cnt += 1
    return tot / cnt


def spacing(points: Sequence[Sequence[float]]) -> float:
    n = len(points)
    if n < 2:
        return 0.0
    dmin = []
    for i in range(n):
        dmin.append(min(sum(abs(x - y) for x, y in zip(points[i], points[j]))
                        for j in range(n) if j != i))
    mean = sum(dmin) / n
    return math.sqrt(sum((d - mean) ** 2 for d in dmin) / (n - 1))


def igd(points: Sequence[Sequence[float]], reference: Sequence[Sequence[float]]) -> float:
    if not points:
        return math.inf
    return sum(min(math.dist(r, p) for p in points) for r in reference) / len(reference)


def coverage(points: Sequence[Sequence[float]], reference: Sequence[Sequence[float]], tol: float = 1e-6) -> float:
    if not reference:
        return 0.0
    hit = sum(1 for r in reference if any(math.dist(r, p) <= tol for p in points))
    return hit / len(reference)
