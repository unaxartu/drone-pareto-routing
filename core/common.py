from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .decoder import decode_scalar
from .instance import Instance


@dataclass
class Scales:
    d: float
    r: float
    n: float


def nearest_neighbour(inst: Instance, cost) -> List[int]:
    left = set(inst.destinations)
    cur = inst.hub
    perm = []
    while left:
        nxt = min(left, key=lambda v: (cost(cur, v), v))
        perm.append(nxt)
        left.remove(nxt)
        cur = nxt
    return perm


def compute_scales(inst: Instance) -> Scales:
    perm = nearest_neighbour(inst, lambda i, j: inst.D[i][j])
    labs = decode_scalar(inst, perm, 1.0, 0.0)
    best = min(labs, key=lambda l: l[0])
    return Scales(d=max(best[1], 1.0), r=max(best[2], 1e-6), n=float(max(1, min(l[3] for l in labs))))


def weight_vectors(k: int, w_recharge: Sequence[float] = (0.0,)) -> List[Tuple[float, float, float]]:
    out = []
    for wn in w_recharge:
        for i in range(k):
            a = i / (k - 1) if k > 1 else 0.5
            out.append(((1 - wn) * a, (1 - wn) * (1 - a), wn))
    return out


def scalar_weights(weights: Tuple[float, float, float], sc: Scales) -> Tuple[float, float, float]:
    wd, wr, wn = weights
    return (wd + 1e-3) / sc.d, (wr + 1e-3) / sc.r, (wn + 1e-3) / sc.n
