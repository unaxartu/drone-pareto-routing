from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from core.geometry import convex_hull, point_in_polygon
from core.instance import Instance
from core.visibility import build_arcs

AREA = 10_000.0
DRONE = {"airspeed": 15.0, "e0_wh_per_m": 0.02, "kappa": 0.6, "reserve_frac": 0.15}

MAIN = [("city_N10", 10, 3, 3, 103), ("city_N15", 15, 3, 4, 102),
        ("city_N20", 20, 4, 4, 103), ("city_N25", 25, 4, 5, 104)]
SCALING = [("scal_N06", 6, 3, 3, 201), ("scal_N07", 7, 3, 3, 202), ("scal_N08", 8, 3, 3, 203),
           ("scal_N09", 9, 3, 3, 204), ("scal_N11", 11, 3, 3, 205), ("scal_N12", 12, 3, 3, 206)]


def _random_polygon(rng, cx, cy, rad):
    k = rng.randint(5, 8)
    pts = []
    for i in range(k):
        ang = 2 * math.pi * i / k + rng.uniform(-0.3, 0.3)
        rr = rad * rng.uniform(0.65, 1.0)
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return convex_hull(pts)


def _free(p, polys, margin=150.0):
    for poly in polys:
        if point_in_polygon(p, poly):
            return False
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ax, ay, bx, by = *a, *b
            dx, dy = bx - ax, by - ay
            t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
            if math.dist(p, (ax + t * dx, ay + t * dy)) < margin:
                return False
    return True


def generate(name, n_dest, n_chg, n_poly, seed, target_recharges=2.5):
    rng = random.Random(seed)
    hub = (AREA / 2 + rng.uniform(-400, 400), AREA / 2 + rng.uniform(-400, 400))
    polys, circles = [], []
    while len(polys) < n_poly:
        rad = rng.uniform(700, 1400)
        c = (rng.uniform(rad + 300, AREA - rad - 300), rng.uniform(rad + 300, AREA - rad - 300))
        if math.dist(c, hub) < rad + 700:
            continue
        if any(math.dist(c, c2) < rad + r2 + 400 for c2, r2 in circles):
            continue
        circles.append((c, rad))
        polys.append(_random_polygon(rng, c[0], c[1], rad))
    chargers = []
    cands = [(rng.uniform(800, AREA - 800), rng.uniform(800, AREA - 800)) for _ in range(400)]
    cands = [p for p in cands if _free(p, polys, 250)]
    for _ in range(n_chg):
        best = max(cands, key=lambda p: min([math.dist(p, hub)] + [math.dist(p, q) for q in chargers]))
        chargers.append(best)
    dests = []
    while len(dests) < n_dest:
        p = (rng.uniform(300, AREA - 300), rng.uniform(300, AREA - 300))
        if not _free(p, polys, 150):
            continue
        if any(math.dist(p, q) < 250 for q in dests + chargers + [hub]):
            continue
        dests.append(p)
    zones = []
    for _ in range(6 + n_dest // 3):
        zones.append({"x": round(rng.uniform(500, AREA - 500), 1), "y": round(rng.uniform(500, AREA - 500), 1),
                      "radius": round(rng.uniform(450, 1200), 1), "intensity": round(rng.uniform(2.0, 10.0), 2),
                      "kind": rng.choice(["school", "hospital", "stadium", "residential"])})
    ang = rng.uniform(0, 2 * math.pi)
    speed = rng.uniform(3.0, 8.0)
    wind = {"vx": round(speed * math.cos(ang), 3), "vy": round(speed * math.sin(ang), 3)}

    nodes = [{"id": 0, "type": "hub", "x": round(hub[0], 1), "y": round(hub[1], 1)}]
    for p in dests:
        nodes.append({"id": len(nodes), "type": "delivery", "x": round(p[0], 1), "y": round(p[1], 1)})
    for p in chargers:
        nodes.append({"id": len(nodes), "type": "charger", "x": round(p[0], 1), "y": round(p[1], 1)})

    data = {
        "name": name, "seed": seed, "area_m": [0, 0, AREA, AREA],
        "nodes": nodes,
        "no_fly_zones": [[[round(x, 1), round(y, 1)] for x, y in poly] for poly in polys],
        "risk_zones": zones, "risk_base_per_km": 0.1, "wind": wind,
        "safety_margin_m": 40.0,
        "drone": dict(DRONE, battery_wh=1.0),
    }
    coords = [(n["x"], n["y"]) for n in nodes]
    edges, n_wp = build_arcs(coords, data["no_fly_zones"], zones, 0.1,
                             (wind["vx"], wind["vy"]), data["drone"], data["safety_margin_m"])
    data["edges"] = edges
    C = {(e["from"], e["to"]): e["battery"] for e in edges}
    chg = [0] + [n["id"] for n in nodes if n["type"] == "charger"]
    feas = max(min(C[(s, v)] for s in chg) + min(C[(v, s)] for s in chg)
               for v in range(1, n_dest + 1))
    left, cur, e_nn = set(range(1, n_dest + 1)), 0, 0.0
    while left:
        nxt = min(left, key=lambda v: C[(cur, v)])
        e_nn += C[(cur, nxt)]
        left.remove(nxt)
        cur = nxt
    e_nn += C[(cur, 0)]
    usable = max(1.10 * feas, e_nn / target_recharges)
    data["drone"]["battery_wh"] = round(usable / (1 - DRONE["reserve_frac"]) + 0.5, 1)
    data["meta"] = {"visibility_waypoints": n_wp, "feasibility_min_wh": round(feas, 2),
                    "nn_tour_energy_wh": round(e_nn, 2)}
    Instance.from_dict(json.loads(json.dumps(data)))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="instances")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "scaling").mkdir(parents=True, exist_ok=True)
    for spec, sub in [(MAIN, out), (SCALING, out / "scaling")]:
        for name, n, k, p, seed in spec:
            data = generate(name, n, k, p, seed)
            (sub / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
            inst = Instance.from_dict(data)
            print(f"  {inst.summary()}")


if __name__ == "__main__":
    main()
