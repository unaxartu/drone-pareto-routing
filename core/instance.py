from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .visibility import Obstacles, build_arcs

INF = math.inf


@dataclass
class Instance:
    name: str
    coords: List[Tuple[float, float]]
    node_types: List[str]
    polygons: List[List[Tuple[float, float]]]
    risk_zones: List[dict]
    wind: Tuple[float, float]
    drone: dict
    risk_base_per_km: float
    raw: dict = field(repr=False, default_factory=dict)
    D: List[List[float]] = field(default_factory=list, repr=False)
    R: List[List[float]] = field(default_factory=list, repr=False)
    C: List[List[float]] = field(default_factory=list, repr=False)
    waypoints: Dict[Tuple[int, int], List[Tuple[float, float]]] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.hub = 0
        self.destinations = [i for i, t in enumerate(self.node_types) if t == "delivery"]
        self.stations = [i for i, t in enumerate(self.node_types) if t == "charger"]
        self.chargers = [self.hub] + self.stations
        self.n_nodes = len(self.coords)
        self.capacity = self.drone["battery_wh"] * (1.0 - self.drone.get("reserve_frac", 0.0))

    @property
    def N(self) -> int:
        return len(self.destinations)

    @classmethod
    def load(cls, path: str | Path, rebuild: bool = False) -> "Instance":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, rebuild=rebuild)

    @classmethod
    def from_dict(cls, data: dict, rebuild: bool = False) -> "Instance":
        nodes = sorted(data["nodes"], key=lambda n: n["id"])
        if nodes[0]["type"] != "hub":
            raise ValueError("El nodo 0 debe ser el hub")
        inst = cls(
            name=data.get("name", "instance"),
            coords=[(float(n["x"]), float(n["y"])) for n in nodes],
            node_types=[n["type"] for n in nodes],
            polygons=[[tuple(map(float, p)) for p in poly] for poly in data["no_fly_zones"]],
            risk_zones=data.get("risk_zones", []),
            wind=(data["wind"]["vx"], data["wind"]["vy"]),
            drone=data["drone"],
            risk_base_per_km=data.get("risk_base_per_km", 0.1),
            raw=data,
        )
        edges = data.get("edges")
        if rebuild or not edges:
            edges, _ = build_arcs(inst.coords, inst.polygons, inst.risk_zones,
                                  inst.risk_base_per_km, inst.wind, inst.drone,
                                  data.get("safety_margin_m", 40.0))
            data["edges"] = edges
        inst._load_edges(edges)
        inst.validate()
        inst._precompute()
        return inst

    def _load_edges(self, edges):
        n = self.n_nodes
        self.D = [[0.0] * n for _ in range(n)]
        self.R = [[0.0] * n for _ in range(n)]
        self.C = [[0.0] * n for _ in range(n)]
        seen = set()
        for e in edges:
            i, j = e["from"], e["to"]
            self.D[i][j] = float(e["distance"])
            self.R[i][j] = float(e["risk"])
            self.C[i][j] = float(e["battery"])
            self.waypoints[(i, j)] = [tuple(p) for p in e.get("waypoints", [])]
            seen.add((i, j))
        missing = [(i, j) for i in range(n) for j in range(n) if i != j and (i, j) not in seen]
        if missing:
            raise ValueError(f"Faltan arcos en la instancia: {missing[:5]}...")

    def arc_polyline(self, i: int, j: int) -> List[Tuple[float, float]]:
        return [self.coords[i]] + self.waypoints[(i, j)] + [self.coords[j]]

    def validate(self) -> None:
        obs = Obstacles(self.polygons)
        for k, p in enumerate(self.coords):
            if not obs.point_free(p):
                raise ValueError(f"El nodo {k} está dentro de una zona no-fly")
        for (i, j) in self.waypoints:
            if not obs.polyline_free(self.arc_polyline(i, j)):
                raise ValueError(f"El arco ({i},{j}) atraviesa una zona no-fly")

    def _precompute(self) -> None:
        n = self.n_nodes
        D, R, C = self.D, self.R, self.C
        self.via: List[List[list]] = [[[] for _ in range(n)] for _ in range(n)]
        self.legmin_d = [[0.0] * n for _ in range(n)]
        self.legmin_r = [[0.0] * n for _ in range(n)]
        self.legmin_c = [[0.0] * n for _ in range(n)]
        cap = self.capacity
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                opts = []
                for s in self.chargers:
                    if s == a or s == b:
                        continue
                    if C[s][b] > cap:
                        continue
                    opts.append((s, D[a][s] + D[s][b], R[a][s] + R[s][b], C[a][s], C[s][b]))
                keep = []
                for o in opts:
                    dominated = any(
                        p is not o and p[1] <= o[1] and p[2] <= o[2] and p[3] <= o[3] and p[4] <= o[4]
                        and (p[1] < o[1] or p[2] < o[2] or p[3] < o[3] or p[4] < o[4])
                        for p in opts)
                    if not dominated:
                        keep.append(o)
                self.via[a][b] = keep
                self.legmin_d[a][b] = min([D[a][b]] + [o[1] for o in keep])
                self.legmin_r[a][b] = min([R[a][b]] + [o[2] for o in keep])
                self.legmin_c[a][b] = min([C[a][b]] + [o[3] + o[4] for o in keep])

    def to_json(self) -> dict:
        return self.raw

    def summary(self) -> str:
        return (f"{self.name}: N={self.N} destinos, {len(self.stations)} cargadores, "
                f"{len(self.polygons)} zonas no-fly, {len(self.risk_zones)} zonas sensibles, "
                f"batería útil={self.capacity:.1f} Wh")
