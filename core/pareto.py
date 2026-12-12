from __future__ import annotations

import math
from typing import Callable, List, Sequence

EPS = 1e-9


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    better = False
    for x, y in zip(a, b):
        if x > y + EPS:
            return False
        if x < y - EPS:
            better = True
    return better


def weakly_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + EPS for x, y in zip(a, b))


def nondominated(items: list, key: Callable = lambda s: s.objectives) -> list:
    items = sorted(items, key=lambda s: tuple(key(s)))
    out: list = []
    for it in items:
        f = key(it)
        if not any(weakly_dominates(key(o), f) for o in out):
            out = [o for o in out if not dominates(f, key(o))]
            out.append(it)
    return out


def fast_nondominated_sort(objs: List[Sequence[float]]) -> List[List[int]]:
    n = len(objs)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                S[p].append(q)
            elif dominates(objs[q], objs[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs: List[Sequence[float]]) -> List[float]:
    n = len(objs)
    if n <= 2:
        return [math.inf] * n
    m = len(objs[0])
    dist = [0.0] * n
    for k in range(m):
        order = sorted(range(n), key=lambda i: objs[i][k])
        lo, hi = objs[order[0]][k], objs[order[-1]][k]
        dist[order[0]] = dist[order[-1]] = math.inf
        if hi - lo < EPS:
            continue
        for idx in range(1, n - 1):
            dist[order[idx]] += (objs[order[idx + 1]][k] - objs[order[idx - 1]][k]) / (hi - lo)
    return dist


class ParetoArchive:

    def __init__(self, max_size: int | None = None):
        self.items: list = []
        self.max_size = max_size

    def add(self, sol) -> bool:
        f = sol.objectives
        for o in self.items:
            if weakly_dominates(o.objectives, f):
                return False
        self.items = [o for o in self.items if not dominates(f, o.objectives)]
        self.items.append(sol)
        if self.max_size and len(self.items) > self.max_size:
            cd = crowding_distance([o.objectives for o in self.items])
            worst = min(range(len(self.items)), key=lambda i: cd[i])
            self.items.pop(worst)
        return True

    def dominated_by_archive(self, f: Sequence[float]) -> bool:
        return any(weakly_dominates(o.objectives, f) for o in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)
