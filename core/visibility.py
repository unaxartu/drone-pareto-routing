from __future__ import annotations

import heapq
import math
from typing import Dict, List, Sequence, Tuple

from .geometry import (Point, point_in_polygon, polygon_bbox, segment_disk_length,
                       segment_hits_polygon, offset_convex_vertices)


class Obstacles:

    def __init__(self, polygons: Sequence[Sequence[Point]]):
        self.polygons = [list(map(tuple, p)) for p in polygons]
        self.bboxes = [polygon_bbox(p) for p in self.polygons]

    def segment_free(self, a: Point, b: Point) -> bool:
        for poly, bb in zip(self.polygons, self.bboxes):
            if segment_hits_polygon(a, b, poly, bb):
                return False
        return True

    def point_free(self, p: Point) -> bool:
        return not any(point_in_polygon(p, poly) for poly in self.polygons)

    def polyline_free(self, pts: Sequence[Point]) -> bool:
        return all(self.segment_free(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def segment_risk(a: Point, b: Point, risk_zones, risk_base_per_km: float) -> float:
    length = math.dist(a, b)
    r = risk_base_per_km * length / 1000.0
    for z in risk_zones:
        r += z["intensity"] * segment_disk_length(a, b, (z["x"], z["y"]), z["radius"]) / 1000.0
    return r


def segment_energy(a: Point, b: Point, wind: Tuple[float, float], drone: dict) -> float:
    length = math.dist(a, b)
    if length == 0.0:
        return 0.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    headwind = -(wind[0] * ux + wind[1] * uy)
    factor = 1.0 + drone["kappa"] * headwind / drone["airspeed"]
    return drone["e0_wh_per_m"] * length * max(0.5, factor)


def polyline_weights(pts: Sequence[Point], risk_zones, risk_base, wind, drone) -> Tuple[float, float, float]:
    d = r = c = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d += math.dist(a, b)
        r += segment_risk(a, b, risk_zones, risk_base)
        c += segment_energy(a, b, wind, drone)
    return d, r, c


def build_visibility_graph(nodes: Sequence[Point], obstacles: Obstacles, margin: float):
    waypoints: List[Point] = []
    for poly in obstacles.polygons:
        for w in offset_convex_vertices(poly, margin):
            if obstacles.point_free(w):
                waypoints.append(w)
    pts = list(map(tuple, nodes)) + waypoints
    n = len(pts)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if obstacles.segment_free(pts[i], pts[j]):
                d = math.dist(pts[i], pts[j])
                adj[i].append((j, d))
                adj[j].append((i, d))
    return pts, adj


def shortest_paths_from(src: int, n_inst: int, pts, adj) -> Dict[int, List[int]]:
    dist = [math.inf] * len(pts)
    prev = [-1] * len(pts)
    dist[src] = 0.0
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u != src and u < n_inst:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    paths: Dict[int, List[int]] = {}
    for t in range(n_inst):
        if t == src or math.isinf(dist[t]):
            continue
        seq = [t]
        while seq[-1] != src:
            seq.append(prev[seq[-1]])
        paths[t] = seq[::-1]
    return paths


def build_arcs(nodes: Sequence[Point], polygons, risk_zones, risk_base, wind, drone, margin: float):
    obstacles = Obstacles(polygons)
    pts, adj = build_visibility_graph(nodes, obstacles, margin)
    n_inst = len(nodes)
    arcs = []
    for s in range(n_inst):
        paths = shortest_paths_from(s, n_inst, pts, adj)
        for t in range(n_inst):
            if t == s:
                continue
            if t not in paths:
                raise ValueError(f"No existe camino libre de zonas no-fly entre {s} y {t}")
            poly = [pts[k] for k in paths[t]]
            d, r, c = polyline_weights(poly, risk_zones, risk_base, wind, drone)
            arcs.append({
                "from": s, "to": t,
                "distance": round(d, 3), "risk": round(r, 5), "battery": round(c, 4),
                "waypoints": [[round(x, 2), round(y, 2)] for (x, y) in poly[1:-1]],
            })
    return arcs, len(pts) - n_inst
