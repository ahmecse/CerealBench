# Contributing to CerealBench

Thanks for helping improve the benchmark code.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/verify_repo.py
python scripts/verify_artifacts.py
```

Python 3.10 or newer is required. The pinned environment was tested with Python 3.14.8.

## What to contribute

- Reproducibility fixes and additional checks for the CPU benchmark or the audited o-means port.
- Documentation corrections where a statement does not match the saved evidence.
- New analyses that keep the protocol unchanged, or clearly pre-registered extensions on new datasets.

Changes to the benchmark protocol, metrics, or seed policy should be discussed in an issue first, because the benchmark reports a fixed protocol.

## Evidence rules

- Do not change a reported number without the saved CSV, JSON, or log that produces it.
- Do not add a claim that the existing evidence does not support.
- If you add a new result, include the command, seed range, environment, and output file.
- Keep the distinction between the CPU port (o-means-dagger) and the official CUDA/Triton reference explicit.

## Pull requests

1. Open an issue for non-trivial changes.
2. Keep the diff focused. Update the README or CHANGELOG when behavior changes.
3. Run the tests and the repository audits.
4. Fill in the pull request template and state what was verified.

## Style

- Python: standard library, four-space indentation, type hints where they help.
- Do not reformat unrelated code.
- Documentation: plain Markdown, no em dashes in user-facing text.

## License

By contributing, you agree that your code contributions are licensed under the MIT License and that data contributions remain under CC BY-SA 3.0 where applicable.
