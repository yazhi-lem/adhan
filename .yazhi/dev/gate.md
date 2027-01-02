# Gate — adhan

Status: current · Verified: 2027-01-02 against `main`

Run `./check.sh` from the repo root for the unified local gate (same interface across Yazhi repos: `--quick`, `--only id,id`, `--skip id,id`, `--list-gates`, `--help`; logs in `.check/logs/`). Raw commands below.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,jax,tamil-nlp]"

ruff check src/ tests/ scripts/
mypy src/adhan_slm --ignore-missing-imports
pytest -m "not integration" -q      # CI test gate
pytest -q                           # full suite when the environment supports it

# tokenizer sanity (fast, no JAX)
python -m pytest tests/test_common_scripts.py tests/test_tokenizer_hardening.py src/adhan_slm/tokenizer -q
```

Purity gate when touching tokenizer/datasheet outputs: see `docs/DEV.md` §2c (`adhan-purity ...`). Voice training foundation gate: `docs/voice/FOUNDATIONS.md` (F0–F5). State the commands you ran and their results in the PR body; name anything unrun under **Gaps**.
