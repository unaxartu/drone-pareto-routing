PY ?= python3
ALGO ?= hybrid
INSTANCE ?= instances/city_N25.json

.PHONY: help install run solve demo test generate experiments quick analyze clean

help:
	@echo "make install      -> instala dependencias (matplotlib, pytest)"
	@echo "make run          -> resuelve INSTANCE con los 4 algoritmos (demo, ~1-2 min)"
	@echo "make solve        -> resuelve INSTANCE con ALGO (bb|geo|mosa|hybrid)"
	@echo "make test         -> juego de tests"
	@echo "make experiments  -> batería completa (5 réplicas + escalado, ~30 min con 2 CPU)"
	@echo "make quick        -> batería reducida (1 réplica, B&B 5 s) en results/raw_quick"
	@echo "make analyze      -> métricas, tablas y gráficas a partir de results/raw"

install:
	$(PY) -m pip install -r requirements.txt

run: demo

demo:
	@for a in geo mosa hybrid bb; do \
		$(PY) main.py solve --algo $$a --instance $(INSTANCE) --time-limit 30 --out results/demo_$$a.json || exit 1; \
	done

solve:
	$(PY) main.py solve --algo $(ALGO) --instance $(INSTANCE) --out results/solve_$(ALGO).json

test:
	$(PY) -m pytest -q tests

generate:
	$(PY) main.py generate

experiments:
	$(PY) main.py experiments --reps 5 --time-limit 60
	$(PY) main.py analyze

quick:
	$(PY) main.py experiments --quick
	RAW_DIR=results/raw_quick FIG_DIR=results/raw_quick/figures $(PY) main.py analyze

analyze:
	$(PY) main.py analyze

clean:
	rm -rf results/raw_quick results/demo_*.json .pytest_cache **/__pycache__
