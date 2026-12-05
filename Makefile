IMAGE ?= yubi-illiq

.PHONY: run local test clean

# ONE COMMAND: build the container and run the whole pipeline end to end (~1-2 min incl. build).
# The report is written to ./results/report.md and ./results/benchmark.json
run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE)

# Same pipeline without Docker (needs Python 3.12 + `pip install -r requirements.txt`).
local:
	PYTHONPATH=src python3 -m illiq.demo --seeds 5 --out results

# Unit, edge-case and invariant tests (stdlib unittest; no extra dependencies).
test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

clean:
	rm -rf results/*.json results/*.md
