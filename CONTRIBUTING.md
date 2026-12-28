# Contributing to Adhan

Use Python 3.10 or newer. From a fresh checkout, set up the CPU development environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,jax,tamil-nlp]"
```

CPU-only development and training are supported. For CUDA training, use a Linux host with a compatible NVIDIA GPU and install the `jax-cuda` extra in place of `jax`. See the [CPU training guide](docs/training/CPU_TRAINING.md) and [development commands](docs/DEV.md) for setup details.

## Run checks

Run these commands from the repository root:

```bash
pytest tests/  # all tests, including integration and slow
pytest -m "not integration" tests/
black --check src/ tests/ scripts/
isort --check-only src/ tests/ scripts/
ruff check src/ tests/ scripts/
mypy src/adhan_slm --ignore-missing-imports --no-error-summary
```

- The second pytest command matches the main CI test job and skips tests marked `integration`, which may be slower or need extra resources. Some integration tests are also marked `slow`, so `-m "not slow"` skips only that long-running subset, while `-m "not integration"` skips all of `tests/integration`.
- The ruff paths match the lint workflow.
- mypy is advisory: the type-check workflow runs it with `continue-on-error: true`, so type errors do not block CI.

Before changing the trainer or data pipeline, run its wiring check on a small batch:

```bash
adhan train --overfit-batch
```

## Open a pull request

Keep each pull request focused on one change, link the issue, and report which checks you ran. Preserve Tamil grapheme clusters when splitting, counting, or formatting text. Include a Tamil example when changing text processing.
