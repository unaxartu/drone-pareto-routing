from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.metrics import (coverage, hypervolume_3d, igd, mean_pairwise_distance, normalize,
                          spacing)
from core.pareto import nondominated

import os
RAW = Path(os.environ.get("RAW_DIR", "results/raw"))
FIG = Path(os.environ.get("FIG_DIR", "figures"))
ALGOS = ["bb", "geo", "mosa", "hybrid"]
LABEL = {"bb": "B&B exacto", "geo": "Heur. geométrica", "mosa": "MOSA", "hybrid": "Geo + MOSA"}
COLOR = {"bb": "#191919", "geo": "#f47230", "mosa": "#00b894", "hybrid": "#257de0"}
MARK = {"bb": "o", "geo": "s", "mosa": "^", "hybrid": "D"}
REF = (1.1, 1.1, 1.1)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": "#444444", "ytick.color": "#444444", "font.family": "DejaVu Sans",
    "savefig.dpi": 200,
})


class P:
    def __init__(self, f):
        self.objectives = tuple(f)


def load_runs():
    runs = []
    for f in sorted(RAW.glob("*.json")):
        d = json.loads(f.read_text())
        d["objs"] = [(s["distance_m"], s["risk"], s["recharges"]) for s in d["front"]]
        runs.append(d)
    return runs


def ms(xs):
    xs = list(xs)
    if not xs:
        return float("nan"), float("nan")
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    FIG.mkdir(exist_ok=True)
    runs = load_runs()
    if not runs:
        raise SystemExit("No hay resultados en results/raw. Ejecuta antes: python main.py experiments")
    main_runs = [r for r in runs if r["instance"].startswith("city_")]
    by_inst = defaultdict(list)
    for r in main_runs:
        by_inst[r["instance"]].append(r)
    insts = sorted(by_inst, key=lambda n: int(n.split("N")[1]))

    refs, norms, rows = {}, {}, []
    for name in insts:
        allp = [P(o) for r in by_inst[name] for o in r["objs"]]
        ref = sorted({p.objectives for p in nondominated(allp)})
        ideal = [min(p[k] for p in ref) for k in range(3)]
        nadir = [max(p[k] for p in ref) for k in range(3)]
        refs[name] = {"front": ref, "ideal": ideal, "nadir": nadir}
        ref_n = normalize(ref, ideal, nadir)
        hv_ref = hypervolume_3d(ref_n, REF)
        norms[name] = (ideal, nadir, ref_n, hv_ref)
        for a in ALGOS:
            rr = [r for r in by_inst[name] if r["algorithm"] == a and not r["memory_run"]]
            mem = [r for r in by_inst[name] if r["algorithm"] == a and r["memory_run"]]
            if not rr:
                continue
            m = defaultdict(list)
            for r in rr:
                pn = normalize(r["objs"], ideal, nadir)
                m["time"].append(r["time_s"])
                m["hv"].append(hypervolume_3d(pn, REF))
                m["hvr"].append(100 * hypervolume_3d(pn, REF) / hv_ref if hv_ref > 0 else 0)
                m["div"].append(mean_pairwise_distance(pn))
                m["spc"].append(spacing(pn))
                m["igd"].append(igd(pn, ref_n))
                m["cov"].append(100 * coverage([tuple(round(x, 6) for x in o) for o in r["objs"]],
                                               [tuple(round(x, 6) for x in o) for o in ref]))
                m["size"].append(len(r["objs"]))
            row = {"instance": name, "N": rr[0]["N"], "algorithm": a, "reps": len(rr),
                   "peak_mib": mem[0]["peak_mib"] if mem else float("nan"),
                   "proven_optimal": all(r["stats"].get("proven_optimal", False) for r in rr) if a == "bb" else "",
                   "ref_size": len(ref)}
            for k, v in m.items():
                row[k + "_mean"], row[k + "_sd"] = ms(v)
            rows.append(row)

    OUT = RAW.parent if RAW.name == "raw" else RAW
    OUT.mkdir(exist_ok=True)
    keys = list(rows[0].keys())
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "reference_fronts.json").write_text(json.dumps(refs, indent=1))
    with open(OUT / "summary_table.tex", "w") as f:
        for row in rows:
            star = "$^{*}$" if row["algorithm"] == "bb" and row["proven_optimal"] else ""
            tm, ts = row['time_mean'], row['time_sd']
            dec = 3 if tm < 1 else 2
            name = LABEL[row['algorithm']].replace("&", "\\&")
            f.write(f"{row['N']} & {name}{star} & "
                    f"{tm:.{dec}f} $\\pm$ {ts:.{dec}f} & {row['peak_mib']:.2f} & "
                    f"{row['size_mean']:.1f} & {row['hvr_mean']:.1f} $\\pm$ {row['hvr_sd']:.1f} & "
                    f"{row['div_mean']:.3f} & {row['igd_mean']:.3f} & {row['cov_mean']:.0f} \\\\\n")
            if row["algorithm"] == ALGOS[-1]:
                f.write("\\midrule\n")
    print_summary(rows)

    fig_time(runs, rows)
    fig_quality(rows)
    fig_fronts(by_inst, insts, refs)
    fig_map(insts[-1], refs[insts[-1]]["front"], by_inst[insts[-1]])
    print(f"Figuras guardadas en {FIG}/")


def print_summary(rows):
    print(f"{'inst':10s} {'algo':7s} {'t(s)':>14s} {'MiB':>6s} {'|F|':>5s} {'HV%':>12s} {'div':>6s} {'IGD':>6s} {'cov%':>5s}")
    for r in rows:
        print(f"{r['instance']:10s} {r['algorithm']:7s} {r['time_mean']:8.3f}±{r['time_sd']:<5.2f} "
              f"{r['peak_mib']:6.2f} {r['size_mean']:5.1f} {r['hvr_mean']:6.1f}±{r['hvr_sd']:<4.1f} "
              f"{r['div_mean']:6.3f} {r['igd_mean']:6.3f} {r['cov_mean']:5.0f}  {r['proven_optimal']}")


def fig_time(runs, rows):
    t = defaultdict(list)
    proven = defaultdict(list)
    for r in runs:
        if r["memory_run"]:
            continue
        t[(r["algorithm"], r["N"])].append(r["time_s"])
        if r["algorithm"] == "bb":
            proven[r["N"]].append(r["stats"].get("proven_optimal", False))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.6, 1]})
    for a in ALGOS:
        Ns = sorted(n for (aa, n) in t if aa == a)
        mean = [st.mean(t[(a, n)]) for n in Ns]
        sd = [st.stdev(t[(a, n)]) if len(t[(a, n)]) > 1 else 0 for n in Ns]
        ax.errorbar(Ns, mean, yerr=sd, color=COLOR[a], marker=MARK[a], ms=5, lw=1.6, capsize=2,
                    label=LABEL[a], markeredgecolor="white", markeredgewidth=0.6)
        if a == "bb":
            for n, mu in zip(Ns, mean):
                if not all(proven[n]):
                    ax.plot([n], [mu], marker="o", ms=10, mfc="none", mec="#c0392b", mew=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel("tiempo medio (s, log)")
    ax.set_title("Tiempo de ejecución vs. N")
    ax.plot([], [], ls="none", marker="o", ms=8, mfc="none", mec="#c0392b", mew=1.2,
            label="B&B corta en el límite")
    insts = sorted({r["N"] for r in rows})
    width = 0.2
    for k, a in enumerate(ALGOS):
        vals = [next((r["peak_mib"] for r in rows if r["N"] == n and r["algorithm"] == a), 0) for n in insts]
        ax2.bar([i + (k - 1.5) * width for i in range(len(insts))], vals, width * 0.9, color=COLOR[a],
                label=LABEL[a], edgecolor="white", linewidth=0.5)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(insts)), [str(n) for n in insts])
    ax2.set_xlabel("N (destinos)")
    ax2.set_ylabel("memoria pico (MiB, log)")
    ax2.set_title("Memoria pico (tracemalloc)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.5,
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_time_memory.pdf")
    fig.savefig(FIG / "fig_time_memory.png")
    plt.close(fig)


def fig_quality(rows):
    insts = sorted({r["N"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    width = 0.2
    for ax, key, title, ylabel in [
        (axes[0], "hvr", "Hipervolumen dominado (3 objetivos)", "HV (% del frente de referencia)"),
        (axes[1], "div", "Diversidad del frente", "distancia media entre soluciones")]:
        for k, a in enumerate(ALGOS):
            mu = [next((r[key + "_mean"] for r in rows if r["N"] == n and r["algorithm"] == a), 0) for n in insts]
            sd = [next((r[key + "_sd"] for r in rows if r["N"] == n and r["algorithm"] == a), 0) for n in insts]
            ax.bar([i + (k - 1.5) * width for i in range(len(insts))], mu, width * 0.9, yerr=sd,
                   color=COLOR[a], label=LABEL[a], capsize=1.5, edgecolor="white", linewidth=0.5,
                   error_kw={"elinewidth": 0.8, "ecolor": "#444444"})
        ax.set_xticks(range(len(insts)), [str(n) for n in insts])
        ax.set_xlabel("N (destinos)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].set_ylim(0, 105)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_hv_diversity.pdf")
    fig.savefig(FIG / "fig_hv_diversity.png")
    plt.close(fig)


def fig_fronts(by_inst, insts, refs):
    fig, axes = plt.subplots(1, len(insts), figsize=(7.0, 2.35))
    rmarks = {}
    for ax, name in zip(axes, insts):
        ref = refs[name]["front"]
        ax.plot([p[0] / 1000 for p in ref], [p[1] for p in ref], ls="none", marker="o", ms=9,
                mfc="none", mec="#bbbbbb", mew=1.0, label="Frente de referencia", zorder=1)
        for a in ALGOS:
            rr = [r for r in by_inst[name] if r["algorithm"] == a and not r["memory_run"]]
            if not rr:
                continue
            o = rr[0]["objs"]
            ax.scatter([p[0] / 1000 for p in o], [p[1] for p in o], s=16, marker=MARK[a], color=COLOR[a],
                       edgecolor="white", linewidth=0.5, label=LABEL[a], zorder=3)
        for p in (min(ref, key=lambda q: q[0]), min(ref, key=lambda q: q[1])):
            ax.annotate(f"{p[2]} rec.", (p[0] / 1000, p[1]), xytext=(4, 4), textcoords="offset points",
                        fontsize=6.5, color="#555555")
        ax.set_title(f"N = {by_inst[name][0]['N']}  (|R| = {len(ref)})")
        ax.set_xlabel("distancia (km)")
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("riesgo acumulado")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "fig_fronts.pdf")
    fig.savefig(FIG / "fig_fronts.png")
    plt.close(fig)


def fig_map(name, ref, runs):
    from core.instance import Instance
    inst = Instance.load(f"instances/{name}.json")
    sols = [s for r in runs for s in r["front"]]
    def find(obj):
        for s in sols:
            if abs(s["distance_m"] - obj[0]) < 1e-6 and abs(s["risk"] - obj[1]) < 1e-6 and s["recharges"] == obj[2]:
                return s
    sd = find(min(ref, key=lambda q: (q[0], q[1])))
    sr = find(min(ref, key=lambda q: (q[1], q[0])))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    for ax, sol, title, col in [(axes[0], sd, "Mínima distancia", "#257de0"),
                                (axes[1], sr, "Mínimo riesgo", "#00a888")]:
        for z in inst.risk_zones:
            ax.add_patch(plt.Circle((z["x"] / 1000, z["y"] / 1000), z["radius"] / 1000,
                                    color="#f47230", alpha=min(0.35, 0.03 * z["intensity"] + 0.05), lw=0))
        for poly in inst.polygons:
            ax.add_patch(plt.Polygon([(x / 1000, y / 1000) for x, y in poly], closed=True, fc="#444444",
                                     ec="#191919", alpha=0.85, hatch="////", lw=0.8))
        seq = sol["sequence"]
        for a, b in zip(seq[:-1], seq[1:]):
            pl = inst.arc_polyline(a, b)
            ax.plot([p[0] / 1000 for p in pl], [p[1] / 1000 for p in pl], color=col, lw=1.4, zorder=3)
        dx = [inst.coords[v] for v in inst.destinations]
        cx = [inst.coords[v] for v in inst.stations]
        ax.scatter([p[0] / 1000 for p in dx], [p[1] / 1000 for p in dx], s=14, c="#191919", zorder=4,
                   label="destino")
        ax.scatter([p[0] / 1000 for p in cx], [p[1] / 1000 for p in cx], s=46, marker="P", c="#ffcc00",
                   edgecolor="#191919", linewidth=0.7, zorder=5, label="cargador")
        hx, hy = inst.coords[0]
        ax.scatter([hx / 1000], [hy / 1000], s=90, marker="*", c="#ec4647", edgecolor="#191919",
                   linewidth=0.6, zorder=6, label="hub")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(f"{title}: {sol['distance_m'] / 1000:.1f} km, riesgo {sol['risk']:.1f}, "
                     f"{sol['recharges']} recarga{'s' if sol['recharges'] != 1 else ''}", fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("x (km)")
    axes[0].set_ylabel("y (km)")
    h, l = axes[0].get_legend_handles_labels()
    import matplotlib.patches as mpatches
    h += [mpatches.Patch(fc="#444444", hatch="////", ec="#191919"), mpatches.Patch(fc="#f47230", alpha=0.3)]
    l += ["zona no-fly", "zona sensible (más opaca = más riesgo)"]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7.5)
    w = inst.wind
    axes[1].annotate("", xy=(9.3 + w[0] / 8, 9.3 + w[1] / 8), xytext=(9.3, 9.3),
                     arrowprops=dict(arrowstyle="->", color="#191919", lw=1.2))
    axes[1].text(9.3, 8.6, "viento", fontsize=6.5, ha="center")
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    fig.savefig(FIG / "fig_map.pdf")
    fig.savefig(FIG / "fig_map.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
