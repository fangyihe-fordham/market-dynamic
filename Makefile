# ANALYSIS_PLAN.md: `make analysis` rebuilds every analysis table and figure from data/features/.
# Each module skips itself when its inputs, parameters and code are unchanged; FORCE=1 rebuilds all.
PY ?= .venv/bin/python
CFG ?= analysis.yaml
ARGS = --config $(CFG) $(if $(FORCE),--force,)

.PHONY: analysis stages test
analysis: stages

stages:
	$(PY) -m p116a.auctions $(ARGS)
	$(PY) -m p116a.panel $(ARGS)
	$(PY) -m p116a.abnormal $(ARGS)
	$(PY) -m p116a.surprise $(ARGS)
	$(PY) -m p116a.qa $(ARGS)
	$(PY) -m p116a.figs1 $(ARGS)
	$(PY) -m p116a.rq1 $(ARGS)
	$(PY) -m p116a.rq2 $(ARGS)
	$(PY) -m p116a.robust $(ARGS)
	$(PY) -m p116a.confound $(ARGS)

test:
	$(PY) -m pytest -q
