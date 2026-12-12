from __future__ import annotations

import json
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAW = Path("results/raw")
RAW_QUICK = Path("results/raw_quick")


def run_task(task) -> str:
    inst_path, algo, rep, time_limit, memory, outdir = task
    from core.instance import Instance
    from main import check_front, get_solver
    inst = Instance.load(inst_path)
    solver = get_solver(algo)
    if memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    res = solver(inst, seed=rep, time_limit=time_limit)
    dt = time.perf_counter() - t0
    peak = None
    if memory:
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    check_front(inst, res["front"])
    tag = "mem" if memory else f"r{rep}"
    out = Path(outdir) / f"{inst.name}__{algo}__{tag}.json"
    out.write_text(json.dumps({
        "instance": inst.name, "N": inst.N, "algorithm": algo, "rep": rep, "memory_run": memory,
        "time_s": dt, "peak_mib": peak, "time_limit": time_limit, "stats": res["stats"],
        "front": [r.to_dict() for r in res["front"]],
    }), encoding="utf-8")
    return f"{inst.name:10s} {algo:7s} {tag:4s} {dt:8.2f}s |F|={len(res['front'])}"


def run_all(reps: int = 5, time_limit: float = 60.0, workers: int = 2, quick: bool = False) -> None:
    outdir = RAW_QUICK if quick else RAW
    outdir.mkdir(parents=True, exist_ok=True)
    main_inst = sorted(Path("instances").glob("city_N*.json"))
    scal_inst = [] if quick else sorted(Path("instances/scaling").glob("*.json"))
    algos = ["bb", "geo", "mosa", "hybrid"]
    tasks = []
    for p in main_inst:
        for a in algos:
            for r in range(reps):
                tasks.append((str(p), a, r, time_limit, False, str(outdir)))
            if not quick:
                tasks.append((str(p), a, 0, time_limit, True, str(outdir)))
    for p in scal_inst:
        for a in algos:
            for r in range(3):
                tasks.append((str(p), a, r, 5 * time_limit, False, str(outdir)))
    tasks.sort(key=lambda t: (t[1] != "bb", -int(Path(t[0]).stem[-2:])))
    print(f"Lanzando {len(tasks)} ejecuciones con {workers} procesos...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k:3d}/{len(tasks)}] {f.result()}", flush=True)
