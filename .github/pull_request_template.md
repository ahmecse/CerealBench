## Summary

Describe the change in one or two sentences.

## Type of change

- [ ] Bug fix or reproducibility fix
- [ ] Documentation correction
- [ ] New analysis or feature
- [ ] Artifact or release update

## Evidence

State the command, data, or files that support the change. If a reported number changes, cite the saved output that produces it.

## Checklist

- [ ] Tests pass: `python -m unittest discover -s tests -p "test_*.py" -v`
- [ ] Repository audit passes: `python scripts/verify_repo.py`
- [ ] README, docs, or CHANGELOG updated when needed
- [ ] No credentials, private paths, or local data included
