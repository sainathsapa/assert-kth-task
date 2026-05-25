.PHONY: setup fresh test run kernel clean

setup:
	./setup.sh

fresh:
	./setup.sh --fresh

test:
	./.venv/bin/pytest -q

run:
	./.venv/bin/python -m assert_kth.cli --config configs/default.yaml

kernel:
	./.venv/bin/python -m ipykernel install --user --name assert-kth --display-name "Python (assert-kth)"

clean:
	./setup.sh --fresh --skip-install
