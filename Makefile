# Common tasks.  Examples:
#   make test
#   make smoke                             # seconds, no PyTorch: stages A and B, gate, partition, depth study
#   make smoke-full                        # needs PyTorch: every model, sweep runner, DDP, tables
#   make demo-quick                        # the demo on a small graph, in runs/demo-quick/
#   make reproduce                         # every table from the run records, then 8 random published runs again
#   make artifacts figures                 # measured stage A/B artifacts and their figures (no PyTorch)
#   make sweep-table1_ablation tables-table1_ablation
PY ?= python
DATASETS ?= cora citeseer pubmed photo computers

.PHONY: test smoke smoke-full demo demo-quick reproduce diagrams check-diagrams artifacts figures

test:
	$(PY) -m pytest -q

smoke:
	$(PY) scripts/smoke.py --level numpy

smoke-full:
	$(PY) scripts/smoke.py --level full

demo:
	$(PY) examples/demo.py

demo-quick:
	$(PY) examples/demo.py --quick --out runs/demo-quick/output --work runs/demo-quick/work

reproduce:
	$(PY) scripts/reproduce.py tables
	$(PY) scripts/reproduce.py runs

diagrams:
	$(PY) scripts/make_diagrams.py

check-diagrams:
	$(PY) scripts/make_diagrams.py --check

artifacts:
	$(PY) -m nhdp_gnn.artifacts --datasets $(DATASETS) --out artifacts

figures:
	$(PY) scripts/make_figures.py --artifacts artifacts

sweep-%:
	$(PY) -m nhdp_gnn.sweep configs/$*.toml

tables-%:
	$(PY) scripts/make_tables.py configs/$*.toml --out results/$*
