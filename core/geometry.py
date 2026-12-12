from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

Point = Tuple[float, float]
EPS = 1e-9


def orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _sign(v: float) -> int:
    if v > EPS:
        return 1
    if v < -EPS:
        return -1
    return 0


def on_segment(p: Point, q: Point, r: Point) -> bool:
    return (min(p[0], q[0]) - EPS <= r[0] <= max(p[0], q[0]) + EPS and
            min(p[1], q[1]) - EPS <= r[1] <= max(p[1], q[1]) + EPS)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    o1 = _sign(orient(p1, p2, q1))
    o2 = _sign(orient(p1, p2, q2))
    o3 = _sign(orient(q1, q2, p1))
    o4 = _sign(orient(q1, q2, p2))
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, p2, q2):
        return True
    if o3 == 0 and on_segment(q1, q2, p1):
        return True
    if o4 == 0 and on_segment(q1, q2, p2):
        return True
    return False


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > y) != (by > y):
            x_cross = ax + (y - ay) * (bx - ax) / (by - ay)
            if x < x_cross:
                inside = not inside
    return inside


def polygon_bbox(poly: Sequence[Point]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def segment_hits_polygon(a: Point, b: Point, poly: Sequence[Point],
                         bbox: Tuple[float, float, float, float] | None = None) -> bool:
    if bbox is None:
        bbox = polygon_bbox(poly)
    if (max(a[0], b[0]) < bbox[0] or min(a[0], b[0]) > bbox[2] or
            max(a[1], b[1]) < bbox[1] or min(a[1], b[1]) > bbox[3]):
        return False
    m = len(poly)
    for i in range(m):
        if segments_intersect(a, b, poly[i], poly[(i + 1) % m]):
            return True
    mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    return point_in_polygon(mid, poly)


def segment_disk_length(a: Point, b: Point, center: Point, radius: float) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    fx, fy = a[0] - center[0], a[1] - center[1]
    A = dx * dx + dy * dy
    if A < EPS:
        return 0.0
    B = 2.0 * (fx * dx + fy * dy)
    Cc = fx * fx + fy * fy - radius * radius
    disc = B * B - 4.0 * A * Cc
    if disc <= 0.0:
        return 0.0
    sq = math.sqrt(disc)
    t1 = (-B - sq) / (2.0 * A)
    t2 = (-B + sq) / (2.0 * A)
    lo, hi = max(0.0, t1), min(1.0, t2)
    if hi <= lo:
        return 0.0
    return (hi - lo) * math.sqrt(A)


def convex_hull(points: Iterable[Point]) -> List[Point]:
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and orient(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and orient(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: Sequence[Point]) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def offset_convex_vertices(poly: Sequence[Point], margin: float) -> List[Point]:
    n = len(poly)
    ccw = polygon_area(poly) > 0
    out: List[Point] = []
    for i in range(n):
        prev, cur, nxt = poly[i - 1], poly[i], poly[(i + 1) % n]
        turn = orient(prev, cur, nxt)
        convex = turn > 0 if ccw else turn < 0
        if not convex:
            continue
        def outward(p: Point, q: Point) -> Point:
            ex, ey = q[0] - p[0], q[1] - p[1]
            ln = math.hypot(ex, ey) or 1.0
            return (ey / ln, -ex / ln) if ccw else (-ey / ln, ex / ln)
        n1 = outward(prev, cur)
        n2 = outward(cur, nxt)
        bx, by = n1[0] + n2[0], n1[1] + n2[1]
        bl = math.hypot(bx, by) or 1.0
        bx, by = bx / bl, by / bl
        cos_half = max(0.2, bx * n1[0] + by * n1[1])
        k = margin / cos_half
        out.append((cur[0] + bx * k, cur[1] + by * k))
    return out
