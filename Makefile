.PHONY: run test bench clean

run:
	docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine

test:
	docker run --rm yubi-bond-engine python -m pytest -q

bench:
	docker run --rm yubi-bond-engine python benchmarks/run_benchmark.py

clean:
	rm -rf output/*.json .pytest_cache .hypothesis
