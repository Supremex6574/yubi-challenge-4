IMAGE ?= yubi-challenge-4
CALLS ?= 100000

.PHONY: run build test docker-test local-run local-test bench-quick clean

## One command: build the container and run everything end-to-end (< 3 min).
run: build
	mkdir -p artifacts
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" $(IMAGE) python -m src.main --calls $(CALLS)

build:
	docker build -t $(IMAGE) .

## Full automated test suite inside the container.
test: build
	docker run --rm $(IMAGE) python -m pytest -q tests

docker-test: test

## Without Docker (Python 3.10+).
local-run:
	python3 -m src.main --calls $(CALLS)

local-test:
	python3 -m pip install -r requirements.txt
	python3 -m pytest -q tests

bench-quick:
	python3 -m src.main --mode benchmark --calls 10000

clean:
	rm -rf artifacts .pytest_cache .hypothesis
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
