from __future__ import annotations

import math
import random
from typing import List

from core.common import compute_scales, scalar_weights, weight_vectors
from core.decoder import decode_pareto, decode_scalar, route_from_scalar
from core.instance import Instance
from core.pareto import ParetoArchive


def _neighbour(perm: List[int], rng: random.Random) -> List[int]:
    n = len(perm)
    u = rng.random()
    p = perm[:]
    if u < 0.5:
        i, j = sorted(rng.sample(range(n), 2))
        p[i:j + 1] = reversed(p[i:j + 1])
    elif u < 0.8:
        L = rng.randint(1, min(3, n - 1))
        i = rng.randrange(0, n - L + 1)
        block = p[i:i + L]
        del p[i:i + L]
        k = rng.randrange(0, len(p) + 1)
        p[k:k] = block
    else:
        i, j = rng.sample(range(n), 2)
        p[i], p[j] = p[j], p[i]
    return p


class MOSA:
    def __init__(self, inst: Instance, seed: int = 0, evals_per_node: int = 2000, n_chains: int = 10,
                 archive_size: int = 100, init: str = "random"):
        self.inst = inst
        self.rng = random.Random(seed)
        self.budget = evals_per_node * inst.N
        self.n_chains = n_chains
        self.archive = ParetoArchive(max_size=archive_size)
        self.init = init
        self.evals = 0

    def _eval(self, perm, w):
        wd, wr, wn = w
        labs = decode_scalar(self.inst, perm, wd, wr)
        self.evals += 1
        if not labs:
            return math.inf, []
        best = min(labs, key=lambda l: l[0] + wn * l[3])
        return best[0] + wn * best[3], labs

    def _offer(self, perm, labs):
        for lab in labs:
            f = (lab[1], lab[2], lab[3])
            if not self.archive.dominated_by_archive(f):
                self.archive.add(route_from_scalar(self.inst, perm, lab))

    def solve(self):
        inst, rng = self.inst, self.rng
        sc = compute_scales(inst)
        if self.init == "geo":
            from geo_heuristic.geo import solve as geo_solve
            for rt in geo_solve(inst)["front"]:
                self.archive.add(rt)
        ws = weight_vectors(self.n_chains // 2, w_recharge=(0.0, 0.3))
        if len(ws) < self.n_chains:
            ws += weight_vectors(self.n_chains - len(ws), (0.15,))
        order = list(range(len(ws)))
        rng.shuffle(order)
        iters = max(50, self.budget // len(ws))
        for c, wi in enumerate(order):
            w = scalar_weights(ws[wi], sc)
            if len(self.archive) == 0:
                perm = inst.destinations[:]
                rng.shuffle(perm)
            else:
                best = min(self.archive.items,
                           key=lambda r: w[0] * r.distance + w[1] * r.risk + w[2] * r.recharges)
                perm = list(best.perm)
            f, labs = self._eval(perm, w)
            tries = 0
            while math.isinf(f) and tries < 100:
                rng.shuffle(perm)
                f, labs = self._eval(perm, w)
                tries += 1
            self._offer(perm, labs)
            deltas = []
            for _ in range(20):
                f2, _ = self._eval(_neighbour(perm, rng), w)
                if f < f2 < math.inf:
                    deltas.append(f2 - f)
            T0 = (sum(deltas) / len(deltas)) / math.log(2) if deltas else 1e-3
            T = T0
            alpha = (1e-3) ** (1.0 / iters)
            cur, fcur = perm, f
            for _ in range(iters):
                cand = _neighbour(cur, rng)
                fc, labs = self._eval(cand, w)
                self._offer(cand, labs)
                if math.isinf(fc):
                    T *= alpha
                    continue
                delta = fc - fcur
                if delta <= 0 or rng.random() < math.exp(-delta / T):
                    cur, fcur = cand, fc
                T *= alpha
        for rt in list(self.archive.items):
            for r2 in decode_pareto(inst, rt.perm):
                self.archive.add(r2)
        return sorted(self.archive.items, key=lambda r: r.objectives)


def solve(inst: Instance, seed: int = 0, init: str = "random", evals_per_node: int = 2000, **_) -> dict:
    m = MOSA(inst, seed=seed, init=init, evals_per_node=evals_per_node)
    front = m.solve()
    return {"front": front, "stats": {"evaluations": m.evals, "init": init}}
