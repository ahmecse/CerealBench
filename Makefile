.PHONY: install test verify reproduce clean

install:
	python -m pip install -r requirements.txt

test:
	python -m unittest discover -s tests -p "test_*.py" -v

verify:
	python scripts/verify_repo.py
	python scripts/verify_artifacts.py

reproduce:
	python scripts/run_all.py

clean:
	rm -rf results figures build dist .pytest_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
