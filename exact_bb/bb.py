from __future__ import annotations

import math
import sys
import time
from typing import List

from core.common import compute_scales, nearest_neighbour, scalar_weights, weight_vectors
from core.decoder import Route, _filter_4d, _reconstruct, decode_pareto
from core.instance import Instance
from core.pareto import ParetoArchive

EPS = 1e-9


class BranchAndBound:
    def __init__(self, inst: Instance, time_limit: float = 60.0, warm_start: bool = True):
        self.inst = inst
        self.time_limit = time_limit
        self.warm_start = warm_start
        self.archive = ParetoArchive()
        self.nodes = 0
        self.pruned = 0
        self.timed_out = False
        n = inst.n_nodes
        self.dest = inst.destinations
        cand = [inst.hub] + self.dest
        self.in_sorted = {}
        self.out_sorted = {}
        for name, M in (("d", inst.legmin_d), ("r", inst.legmin_r), ("c", inst.legmin_c)):
            self.in_sorted[name] = [sorted(((M[u][v], u) for u in cand if u != v)) if v in cand else []
                                    for v in range(n)]
            self.out_sorted[name] = [sorted(((M[u][v], v) for v in cand if v != u)) if u in cand else []
                                     for u in range(n)]

    def _lb(self, cur: int, mask_left: int) -> tuple:
        hub = self.inst.hub
        left = [v for v in self.dest if (mask_left >> v) & 1]
        sources = mask_left | (1 << cur)
        targets = mask_left | (1 << hub)
        out = []
        for name in ("d", "r", "c"):
            lb_in = 0.0
            for v in left + [hub]:
                for val, u in self.in_sorted[name][v]:
                    if (sources >> u) & 1 and u != v:
                        lb_in += val
                        break
            lb_out = 0.0
            for u in left + [cur]:
                for val, v in self.out_sorted[name][u]:
                    if (targets >> v) & 1 and u != v:
                        lb_out += val
                        break
            out.append(max(lb_in, lb_out))
        return tuple(out)

    def _extend(self, labels, a: int, b: int):
        inst = self.inst
        cd, cr, cc = inst.D[a][b], inst.R[a][b], inst.C[a][b]
        cap = inst.capacity
        new = []
        for (d, rho, r, bt, back) in labels:
            if cc <= bt + EPS:
                new.append((d + cd, rho + cr, r, bt - cc, (back, -1)))
            for (s, vd, vr, cas, csb) in inst.via[a][b]:
                if cas <= bt + EPS:
                    new.append((d + vd, rho + vr, r + 1, cap - csb, (back, s)))
        return _filter_4d(new) if new else []

    def solve(self) -> List[Route]:
        inst = self.inst
        self.t0 = time.perf_counter()
        self.sc = compute_scales(inst)
        if self.warm_start:
            for w in weight_vectors(5, (0.0, 0.5)):
                wd, wr, _ = scalar_weights(w, self.sc)
                perm = nearest_neighbour(inst, lambda i, j: wd * inst.D[i][j] + wr * inst.R[i][j])
                for rt in decode_pareto(inst, perm):
                    self.archive.add(rt)
        mask_all = 0
        for v in self.dest:
            mask_all |= 1 << v
        root = [(0.0, 0.0, 0, inst.capacity, None)]
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 10_000))
        try:
            self._dfs(inst.hub, mask_all, [], root)
        except TimeoutError:
            self.timed_out = True
        finally:
            sys.setrecursionlimit(old)
        return sorted(self.archive.items, key=lambda r: r.objectives)

    def _dfs(self, cur: int, mask_left: int, prefix: List[int], labels) -> None:
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() - self.t0 > self.time_limit:
            raise TimeoutError
        inst = self.inst
        if mask_left == 0:
            final = self._extend(labels, cur, inst.hub)
            for lab in final:
                rt = Route(tuple(prefix), _reconstruct(inst, prefix, lab[4]), lab[0], lab[1], lab[2])
                self.archive.add(rt)
            return
        sc = self.sc
        children = []
        for v in self.dest:
            if not (mask_left >> v) & 1:
                continue
            new_labels = self._extend(labels, cur, v)
            rest = mask_left & ~(1 << v)
            lbd, lbr, lbc = self._lb(v, rest)
            kept = []
            for lab in new_labels:
                d, rho, r, bt, _ = lab
                need = lbc - bt
                lbn = r + (math.ceil(need / inst.capacity - 1e-9) if need > 0 else 0)
                bound = (d + lbd, rho + lbr, lbn)
                if not self.archive.dominated_by_archive(bound):
                    kept.append((lab, bound))
            if not kept:
                self.pruned += 1
                continue
            key = min(b[0] / sc.d + b[1] / sc.r for _, b in kept)
            children.append((key, v, kept))
        children.sort(key=lambda t: t[0])
        for _, v, kept in children:
            alive = [lab for lab, b in kept if not self.archive.dominated_by_archive(b)]
            if not alive:
                self.pruned += 1
                continue
            rest = mask_left & ~(1 << v)
            prefix.append(v)
            self._dfs(v, rest, prefix, alive)
            prefix.pop()


def solve(inst: Instance, time_limit: float = 60.0, **_) -> dict:
    bb = BranchAndBound(inst, time_limit=time_limit)
    front = bb.solve()
    return {"front": front, "stats": {"nodes": bb.nodes, "pruned": bb.pruned,
                                      "proven_optimal": not bb.timed_out}}
