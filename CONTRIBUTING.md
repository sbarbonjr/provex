# Contributing

Open an issue before large behavioral changes so the candidate schema and paper
reproducibility path remain stable. For a code change:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Add focused tests for new candidate families, scorers, partitions, CLI options,
or artifact formats. Keep third-party event logs and generated caches out of
Git; add deterministic download/preparation procedures instead.
