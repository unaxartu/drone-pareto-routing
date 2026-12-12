from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .instance import Instance

EPS = 1e-9


@dataclass
class Route:
    perm: Tuple[int, ...]
    sequence: Tuple[int, ...]
    distance: float
    risk: float
    recharges: int

    @property
    def objectives(self) -> Tuple[float, float, int]:
        return (self.distance, self.risk, self.recharges)

    def to_dict(self) -> dict:
        return {"perm": list(self.perm), "sequence": list(self.sequence),
                "distance_m": round(self.distance, 3), "risk": round(self.risk, 5),
                "recharges": self.recharges}


def _reconstruct(inst: Instance, perm: Sequence[int], back) -> Tuple[int, ...]:
    stops: List[int] = []
    node = back
    while node is not None:
        parent, s = node
        stops.append(s)
        node = parent
    stops.reverse()
    seq_nodes = [inst.hub] + list(perm) + [inst.hub]
    out = [inst.hub]
    for k in range(len(seq_nodes) - 1):
        if stops[k] >= 0:
            out.append(stops[k])
        out.append(seq_nodes[k + 1])
    return tuple(out)


def _filter_4d(labels):
    labels.sort(key=lambda l: (l[0], l[1], l[2], -l[3]))
    kept = []
    for lab in labels:
        d, rho, r, bt = lab[0], lab[1], lab[2], lab[3]
        dom = False
        for k in kept:
            if k[1] <= rho + EPS and k[2] <= r and k[3] >= bt - EPS:
                dom = True
                break
        if not dom:
            kept.append(lab)
    return kept


def decode_pareto(inst: Instance, perm: Sequence[int]) -> List[Route]:
    D, R, C, via, cap = inst.D, inst.R, inst.C, inst.via, inst.capacity
    seq = [inst.hub] + list(perm) + [inst.hub]
    labels = [(0.0, 0.0, 0, cap, None)]
    for k in range(len(seq) - 1):
        a, b = seq[k], seq[k + 1]
        cd, cr, cc = D[a][b], R[a][b], C[a][b]
        opts = via[a][b]
        new = []
        for lab in labels:
            d, rho, r, bt, back = lab
            if cc <= bt + EPS:
                new.append((d + cd, rho + cr, r, bt - cc, (back, -1)))
            for (s, vd, vr, cas, csb) in opts:
                if cas <= bt + EPS:
                    new.append((d + vd, rho + vr, r + 1, cap - csb, (back, s)))
        if not new:
            return []
        labels = _filter_4d(new)
    final = []
    for lab in sorted(labels, key=lambda l: (l[0], l[1], l[2])):
        if not any(f[1] <= lab[1] + EPS and f[2] <= lab[2] for f in final):
            final.append(lab)
    perm_t = tuple(perm)
    return [Route(perm_t, _reconstruct(inst, perm, lab[4]), lab[0], lab[1], lab[2]) for lab in final]


def decode_scalar(inst: Instance, perm: Sequence[int], wd: float, wr: float,
                  build_routes: bool = False):
    D, R, C, via, cap = inst.D, inst.R, inst.C, inst.via, inst.capacity
    seq = [inst.hub] + list(perm) + [inst.hub]
    labels = [(0.0, 0, cap, 0.0, 0.0, None)]
    for k in range(len(seq) - 1):
        a, b = seq[k], seq[k + 1]
        cd, cr, cc = D[a][b], R[a][b], C[a][b]
        step = wd * cd + wr * cr
        opts = via[a][b]
        new = []
        for (cost, r, bt, d, rho, back) in labels:
            if cc <= bt + EPS:
                new.append((cost + step, r, bt - cc, d + cd, rho + cr, (back, -1)))
            for (s, vd, vr, cas, csb) in opts:
                if cas <= bt + EPS:
                    new.append((cost + wd * vd + wr * vr, r + 1, cap - csb, d + vd, rho + vr, (back, s)))
        if not new:
            return []
        new.sort(key=lambda l: (l[0], l[1], -l[2]))
        kept = []
        maxbt = {}
        for lab in new:
            r0, b0 = lab[1], lab[2]
            best = -1.0
            for rr, bb in maxbt.items():
                if rr <= r0 and bb > best:
                    best = bb
            if best >= b0 - EPS:
                continue
            kept.append(lab)
            if b0 > maxbt.get(r0, -1.0):
                maxbt[r0] = b0
        labels = kept
    best = {}
    for lab in labels:
        r = lab[1]
        if r not in best or lab[0] < best[r][0]:
            best[r] = lab
    out = []
    min_cost = float("inf")
    for r in sorted(best):
        lab = best[r]
        if lab[0] < min_cost - EPS:
            min_cost = lab[0]
            out.append((lab[0], lab[3], lab[4], r, lab[5]))
    if build_routes:
        perm_t = tuple(perm)
        return [Route(perm_t, _reconstruct(inst, perm, o[4]), o[1], o[2], o[3]) for o in out]
    return out


def route_from_scalar(inst: Instance, perm: Sequence[int], label) -> Route:
    return Route(tuple(perm), _reconstruct(inst, perm, label[4]), label[1], label[2], label[3])


def evaluate_sequence(inst: Instance, sequence: Sequence[int]) -> Tuple[float, float, int, bool, str]:
    if sequence[0] != inst.hub or sequence[-1] != inst.hub:
        return 0, 0, 0, False, "la ruta no empieza/termina en el hub"
    dests = [v for v in sequence if inst.node_types[v] == "delivery"]
    if sorted(dests) != sorted(inst.destinations):
        return 0, 0, 0, False, "no visita cada destino exactamente una vez"
    bt = inst.capacity
    d = rho = 0.0
    r = 0
    for k in range(len(sequence) - 1):
        a, b = sequence[k], sequence[k + 1]
        if a == b:
            return 0, 0, 0, False, "nodo repetido consecutivo"
        d += inst.D[a][b]
        rho += inst.R[a][b]
        bt -= inst.C[a][b]
        if bt < -1e-6:
            return d, rho, r, False, f"batería agotada en el tramo {a}->{b}"
        if b in inst.chargers and k + 1 < len(sequence) - 1:
            r += 1
            bt = inst.capacity
    return d, rho, r, True, "ok"
