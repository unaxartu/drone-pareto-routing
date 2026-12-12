# Planificación multiobjetivo de rutas de drones en entornos urbanos

Actividad 2 — Diseño y análisis de algoritmos. Un dron sale de un *hub* central,
entrega en **N destinos** (cada uno una sola vez) y vuelve al hub, minimizando a la vez:

1. **distancia total** recorrida (m),
2. **riesgo acumulado** al sobrevolar zonas sensibles (colegios, hospitales…),
3. **número de paradas de recarga** (estaciones de carga o el propio hub),

sin invadir nunca las **zonas *no-fly*** (polígonos) y sin agotar la batería.

Se implementan y comparan tres enfoques (cada uno en su carpeta):

| Carpeta | Enfoque | Garantía |
|---|---|---|
| `exact_bb/` | *Branch-and-Bound* multiobjetivo con poda por cotas admisibles | Frente de Pareto **exacto** si termina antes del límite de tiempo |
| `geo_heuristic/` | Grafo de visibilidad + inserción por envolvente convexa + barrido angular + descruce por intersección de segmentos | Determinista, milisegundos |
| `metaheuristic/` | Recocido simulado multiobjetivo (MOSA) con archivo de Pareto acotado por *crowding distance* (NSGA-II). Variante `hybrid`: refina la salida geométrica | Aleatorizado (semilla) |

`core/` contiene lo común: modelo e E/S de instancias, geometría (tema 7),
grafo de visibilidad, decodificador de recargas por programación dinámica,
utilidades de Pareto (dominancia, *fast non-dominated sort*, *crowding*) y métricas
(hipervolumen 3D exacto, diversidad, *spacing*, IGD, cobertura).

## Requisitos e instalación

Python ≥ 3.10. Sin dependencias para resolver; `matplotlib` para gráficas y `pytest` para los tests.

```bash
make install            # = python3 -m pip install -r requirements.txt
```

## Ejecución con un comando

```bash
make run                                        # los 4 algoritmos sobre instances/city_N25.json
make run INSTANCE=instances/city_N10.json       # otra instancia
make solve ALGO=bb INSTANCE=instances/city_N10.json
python main.py solve --algo mosa --instance mi_instancia.json --seed 3 --out results/sol.json
```

`--algo` ∈ {`bb`, `geo`, `mosa`, `hybrid`}. Opciones: `--time-limit` (B&B, s),
`--memory` (memoria pico con `tracemalloc`), `--out` (JSON con el frente).
Cada ruta devuelta se **verifica de forma independiente** (cada destino una vez,
batería ≥ reserva en todo momento, ningún tramo invade un polígono *no-fly*).

Otros comandos:

```bash
make test          # 24 tests (geometría, DP de recargas y B&B contra fuerza bruta, factibilidad...)
make generate      # regenera instances/*.json (semillas fijas -> reproducible)
make experiments   # batería completa: 5 réplicas x 4 instancias x 4 algoritmos + escalado (~30 min, 2 CPU)
make quick         # batería reducida (1 réplica, B&B 5 s) -> results/raw_quick (no pisa el dataset)
make analyze       # métricas -> results/summary.csv, tablas y figures/*.pdf
```

## Formato de instancia (`.json`)

```jsonc
{
  "name": "city_N10",
  "nodes": [ {"id": 0, "type": "hub", "x": 5123.4, "y": 4987.1},
             {"id": 1, "type": "delivery", "x": ..., "y": ...},
             {"id": 11, "type": "charger", "x": ..., "y": ...} ],
  "no_fly_zones": [ [[x, y], [x, y], ...], ... ],          // polígonos simples
  "risk_zones":   [ {"x": .., "y": .., "radius": .., "intensity": ..}, ... ],
  "risk_base_per_km": 0.1,
  "wind": {"vx": 3.2, "vy": -1.1},                          // m/s -> consumo asimétrico
  "drone": {"battery_wh": 285.6, "reserve_frac": 0.15, "e0_wh_per_m": 0.02,
            "kappa": 0.6, "airspeed": 15.0},
  "safety_margin_m": 40.0,
  "edges": [ {"from": 0, "to": 1, "distance": .., "risk": .., "battery": ..,
              "waypoints": [[x, y], ...]}, ... ]            // opcional
}
```

Si `edges` falta, se calcula con el grafo de visibilidad; si está, se **valida**
con los tests de intersección segmento–polígono.

## Dataset

* `instances/city_N{10,15,20,25}.json` — instancias principales (3–5 polígonos *no-fly*, 3–4 cargadores).
* `instances/scaling/scal_N{06..12}.json` — instancias pequeñas para estudiar el crecimiento del B&B exacto.
* `results/raw/` — salida de cada ejecución (tiempo, memoria, frente completo con rutas).
* `results/summary.csv`, `results/reference_fronts.json`, `figures/` — análisis.

Semillas: las instancias usan semillas fijas (ver `experiments/generate_instances.py`).
Para N = 10 se fijó una semilla cuyo frente exacto no es trivial (≥ 5 puntos), de modo que
las métricas de calidad sean informativas; el resto de semillas no se seleccionaron.

## Estructura

```
core/            modelo, geometría, visibilidad, decodificador DP, Pareto y métricas
exact_bb/        Branch-and-Bound multiobjetivo
geo_heuristic/   heurística geométrica
metaheuristic/   recocido simulado multiobjetivo (MOSA / híbrido)
experiments/     generador de instancias, batería experimental y análisis
tests/           juego de tests (pytest)
main.py          CLI única
Makefile
```
