from __future__ import annotations

import math
from typing import List

from core.common import compute_scales, scalar_weights, weight_vectors
from core.decoder import decode_pareto
from core.geometry import convex_hull, segments_intersect
from core.instance import Instance
from core.pareto import ParetoArchive


def _tour_cost(cost, tour: List[int]) -> float:
    return sum(cost(tour[k], tour[k + 1]) for k in range(len(tour) - 1))


def hull_insertion(inst: Instance, cost) -> List[int]:
    pts = [inst.hub] + inst.destinations
    coord_to_node = {inst.coords[v]: v for v in pts}
    hull = [coord_to_node[p] for p in convex_hull([inst.coords[v] for v in pts])]
    if inst.hub not in hull:
        best = min(range(len(hull)), key=lambda k: cost(hull[k], inst.hub) + cost(inst.hub, hull[(k + 1) % len(hull)])
                   - cost(hull[k], hull[(k + 1) % len(hull)]))
        hull.insert(best + 1, inst.hub)
    k = hull.index(inst.hub)
    tour = hull[k:] + hull[:k] + [inst.hub]
    left = set(inst.destinations) - set(tour)
    while left:
        best = None
        for v in left:
            for p in range(len(tour) - 1):
                i, j = tour[p], tour[p + 1]
                base = cost(i, j)
                ratio = (cost(i, v) + cost(v, j)) / base if base > 0 else math.inf
                if best is None or ratio < best[0]:
                    best = (ratio, v, p)
        _, v, p = best
        tour.insert(p + 1, v)
        left.remove(v)
    return tour[1:-1]


def angular_sweep(inst: Instance, clockwise: bool) -> List[int]:
    hx, hy = inst.coords[inst.hub]
    ang = {v: math.atan2(inst.coords[v][1] - hy, inst.coords[v][0] - hx) for v in inst.destinations}
    order = sorted(inst.destinations, key=lambda v: ang[v])
    gaps = [(ang[order[(k + 1) % len(order)]] - ang[order[k]]) % (2 * math.pi) for k in range(len(order))]
    start = (max(range(len(order)), key=lambda k: gaps[k]) + 1) % len(order)
    order = order[start:] + order[:start]
    return order[::-1] if clockwise else order


def uncross(inst: Instance, perm: List[int], cost, max_passes: int = 50) -> List[int]:
    tour = [inst.hub] + perm + [inst.hub]
    n = len(tour)

    def segs(a, b):
        pl = inst.arc_polyline(a, b)
        return [(pl[k], pl[k + 1]) for k in range(len(pl) - 1)]

    def crosses(a, b, c, d) -> bool:
        for p1, p2 in segs(a, b):
            for q1, q2 in segs(c, d):
                if segments_intersect(p1, p2, q1, q2):
                    return True
        return False

    for _ in range(max_passes):
        improved = False
        for i in range(n - 3):
            for j in range(i + 2, n - 1):
                a, b, c, d = tour[i], tour[i + 1], tour[j], tour[j + 1]
                if not crosses(a, b, c, d):
                    continue
                old = _tour_cost(cost, tour[i:j + 2])
                cand = tour[:i + 1] + tour[i + 1:j + 1][::-1] + tour[j + 1:]
                new = _tour_cost(cost, cand[i:j + 2])
                if new < old - 1e-9:
                    tour = cand
                    improved = True
        if not improved:
            break
    return tour[1:-1]


def solve(inst: Instance, n_weights: int = 21, **_) -> dict:
    sc = compute_scales(inst)
    archive = ParetoArchive()
    built = 0
    seen = set()
    perms = []
    for w in weight_vectors(n_weights, w_recharge=(0.0, 0.3)):
        wd, wr, wn = scalar_weights(w, sc)
        wc = wn * sc.n / inst.capacity

        def cost(i, j, wd=wd, wr=wr, wc=wc):
            return wd * inst.D[i][j] + wr * inst.R[i][j] + wc * inst.C[i][j]

        perms.append(uncross(inst, hull_insertion(inst, cost), cost))
        for cw in (False, True):
            perms.append(uncross(inst, angular_sweep(inst, cw), cost))
    for perm in perms:
        key = tuple(perm)
        if key in seen:
            continue
        seen.add(key)
        built += 1
        for rt in decode_pareto(inst, perm):
            archive.add(rt)
    return {"front": sorted(archive.items, key=lambda r: r.objectives),
            "stats": {"distinct_tours": built}}
