from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

from core.decoder import evaluate_sequence
from core.instance import Instance
from core.visibility import Obstacles

ALGOS = {
    "bb": ("exact_bb.bb", {}),
    "geo": ("geo_heuristic.geo", {}),
    "mosa": ("metaheuristic.mosa", {"init": "random"}),
    "hybrid": ("metaheuristic.mosa", {"init": "geo"}),
}


def get_solver(name: str):
    import importlib
    mod, extra = ALGOS[name]
    fn = importlib.import_module(mod).solve
    return lambda inst, **kw: fn(inst, **{**extra, **kw})


def check_front(inst: Instance, front) -> None:
    obs = Obstacles(inst.polygons)
    for rt in front:
        d, r, n, ok, why = evaluate_sequence(inst, rt.sequence)
        if not ok:
            raise AssertionError(f"Ruta infactible: {why}")
        if abs(d - rt.distance) > 1e-3 or abs(r - rt.risk) > 1e-6 or n != rt.recharges:
            raise AssertionError("Los objetivos no coinciden con la reevaluación de la ruta")
        for a, b in zip(rt.sequence[:-1], rt.sequence[1:]):
            if not obs.polyline_free(inst.arc_polyline(a, b)):
                raise AssertionError(f"El arco {a}->{b} invade una zona no-fly")


def cmd_solve(args) -> None:
    inst = Instance.load(args.instance)
    print(inst.summary())
    solver = get_solver(args.algo)
    if args.memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    res = solver(inst, seed=args.seed, time_limit=args.time_limit)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2**20 if args.memory else None
    if args.memory:
        tracemalloc.stop()
    check_front(inst, res["front"])
    print(f"[{args.algo}] {len(res['front'])} soluciones no dominadas en {dt:.3f} s"
          + (f", memoria pico {peak:.2f} MiB" if peak is not None else "") + f"  {res['stats']}")
    print(f"{'distancia (km)':>15} {'riesgo':>9} {'recargas':>9}  secuencia")
    for rt in res["front"]:
        print(f"{rt.distance / 1000:15.3f} {rt.risk:9.3f} {rt.recharges:9d}  {list(rt.sequence)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "instance": inst.name, "algorithm": args.algo, "seed": args.seed, "time_s": dt,
            "peak_mib": peak, "stats": res["stats"], "front": [r.to_dict() for r in res["front"]],
        }, indent=1), encoding="utf-8")
        print(f"Resultado guardado en {args.out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Planificación multiobjetivo de rutas de drones")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="resuelve una instancia .json")
    s.add_argument("--algo", choices=list(ALGOS), required=True)
    s.add_argument("--instance", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--time-limit", type=float, default=60.0, help="límite del B&B (s)")
    s.add_argument("--memory", action="store_true", help="mide memoria pico con tracemalloc")
    s.add_argument("--out", help="fichero .json de salida")
    sub.add_parser("generate", help="genera las instancias de prueba")
    e = sub.add_parser("experiments", help="lanza la batería experimental")
    e.add_argument("--reps", type=int, default=5)
    e.add_argument("--time-limit", type=float, default=60.0)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--quick", action="store_true", help="versión reducida (1 réplica, 5 s)")
    sub.add_parser("analyze", help="métricas, tablas y gráficas")
    args = ap.parse_args(argv)
    if args.cmd == "solve":
        cmd_solve(args)
    elif args.cmd == "generate":
        from experiments.generate_instances import main as gen
        sys.argv = [sys.argv[0]]
        gen()
    elif args.cmd == "experiments":
        from experiments.run_experiments import run_all
        run_all(reps=1 if args.quick else args.reps, time_limit=5.0 if args.quick else args.time_limit,
                workers=args.workers, quick=args.quick)
    elif args.cmd == "analyze":
        from experiments.analyze import main as analyze
        analyze()


if __name__ == "__main__":
    main()
