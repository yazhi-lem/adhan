# AGENTS.md — adhan

Status: current · Owner: Adhan federal lead (Linear) · Verified: 2027-01-02 against `main`

Scope: the agent and developer harness for changing `adhan`. Read this before the first edit of a session. The links below own current detail; this file is the map and the gate.

## Read order

1. [`YAZHI.md`](./YAZHI.md) — identity: vision, mission, ownership, contribution, final goals.
2. [`.yazhi/README.md`](./.yazhi/README.md) — repo-specific agent map; `.yazhi/STRUCTURE.md` is the layout standard.
3. [`README.md`](./README.md) — current direction, install and CLI.
4. [`docs/README.md`](./docs/README.md) — current doc index; retired plans live in [`archives/`](./archives).
5. [`docs/DEV.md`](./docs/DEV.md) — command sequence, purity gates, tokenizer rules.
6. [`docs/strategy/ADHAN_FUSION.md`](./docs/strategy/ADHAN_FUSION.md) and [`docs/strategy/PURE_AND_FAST_E2E.md`](./docs/strategy/PURE_AND_FAST_E2E.md) — pure-Tamil model architecture and purity/speed gates.
7. [`docs/voice/INDIC_VOICE_PLAN.md`](./docs/voice/INDIC_VOICE_PLAN.md) and [`docs/voice/FOUNDATIONS.md`](./docs/voice/FOUNDATIONS.md) — voice model plan and F0–F5 foundations gate before any training.
8. [`docs/behaviour/CAPABILITIES.md`](./docs/behaviour/CAPABILITIES.md) — capabilities and ship bars.
9. [`skills/README.md`](./skills/README.md) — repo-local skills (currently a pointer to shared `yazhi-skills`).

## Hard rules

1. **Kutty is superseded; do not treat it as current work.** The Qwen3-1.7B fine-tune plan was replaced on 9 Nov 2026 (`docs/strategy/KUTTY_FAST_PATH.md` is historical). Current direction is the **Yazhi (`yzh`) harness** (Adhan is the harness worker, `HARNESS_WORKER=adhan`) and **data collection for the pure-Tamil model and voice model** (`docs/strategy/ADHAN_FUSION.md`, `docs/strategy/PURE_AND_FAST_E2E.md`, `docs/voice/INDIC_VOICE_PLAN.md`). Never reintroduce a borrowed checkpoint or tokenizer as the product path.
2. **No claim without a source or an eval.** Cite `docs/reports/`, the datasheet, or a reproducible eval command. If a number is not measured, say "I don't know" (`docs/DEV.md`).
3. **One segmenter.** Every tokenizer path calls `src/adhan_slm/common/scripts.py`; do not add a second segmenter or a duplicate letter table (`docs/DEV.md`).
4. **Do not silently re-tokenize packed shards** or reuse vocabularies built before 9 Nov 2026; regenerate the vocab and record removed-doc counts in the shard `datasheet.json` (`docs/DEV.md`).
5. **Purity gates run before any release or shard claim.** `adhan-purity` exit 0 is the gate (`docs/DEV.md`).
6. **Local-first.** No new cloud dependency on the default path, no committed API keys or personal data; Tamil is processed by grapheme/akshara, never by byte.
7. **No model weights or large generated checkpoints in a docs/test PR.** Keep generated artefacts out of the diff.

## Repo map

| Path | Owns |
|---|---|
| `src/adhan_slm/` | Model, tokenizer, data pipeline, training code |
| `tests/` | Test suite (plus colocated `*_tests.py` modules) |
| `scripts/` | Corpus preparation, CLI entry points, benchmark scripts |
| `data/` | Raw, intermediate and final corpus, eval data |
| `benchmarks/`, `eval_manifests/` | Benchmark fixtures and manifests |
| `docs/` | Doc index, `DEV.md`, ADRs, reports, behaviour, training, tokenizer |
| `docs/strategy/` | Current direction: Adhan Fusion, pure & fast plan, superseded Kutty record |
| `docs/voice/` | Voice model plan, foundations gate (F0–F5) and licence register |
| `skills/` | Repo-local skills directory |
| `archives/` | Retired plans; do not relink as current |

## Development loop

1. **Orient** with `yazhi-code-orient`: read the read order and the module's tests; name the one behaviour changing.
2. **Frame** with `yazhi-code-frame`: one outcome, out-of-scope, main risk.
3. **Implement in slices** with `yazhi-code-implement`; keep the tree runnable.
4. **Test** with `yazhi-code-test`: add the failure case, not only the happy path.
5. **Document** the owning doc when a command, contract, or number changes.
6. **Hand off** with `yazhi-code-handoff` and `org-impactful-change`.

## Gate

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

Purity gate when touching tokenizer/datasheet outputs: see `docs/DEV.md` §2c (`adhan-purity ...`).

## Shared skills — leverage `yazhi-skills`

The portable workflow lives in the [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) collection. Install it once (`claude plugin marketplace add yazhi-lem/yazhi-skills`, then `claude plugin install yazhi-skills@yazhi-skills`) or run `./install.sh` from a clone. Do not copy shared skill text into this repo — cite the skill by name.

| Step | Skill |
|---|---|
| Orient (read-only) | `yazhi-code-orient` |
| Frame one outcome | `yazhi-code-frame` |
| Design across a boundary | `yazhi-code-design`, `code-architect` |
| Implement in slices | `yazhi-code-implement`, `yazhi-code-standards` |
| Test and prove | `yazhi-code-test` |
| Branch, commit, PR | `yazhi-git`, `yazhi-git-commit`, `yazhi-git-pr`, `yazhi-code-handoff` |
| PR scope and evidence | `org-healthy-code`, `org-impactful-change` |
| Cross-repo contract | `org-cross-repo-change` |
| Review | `yazhi-review`, `reviewer-matrix`, `yazhi-pr-comment` |
| Tamil text and UI | `tamil-review`, `language-native-review`, `tamil-content-writing`, `tamil-localization` |
| Security-sensitive diff | `secure-code-review`, `pr-loophole-review`, `llm-security-review` |

Repo-local skills, when present, add rules specific to this tree. Shared skills own the portable workflow. If this file conflicts with the repository tree, trust the tree, fix this file in a small PR, and note it.

## Clean focused PR contract (mandatory)

1. **One outcome per PR.** One issue or behaviour, one short-lived branch, one worktree from `origin/main`. Never commit on `main` or push directly to a protected branch. Do not commit another agent's dirty tree; stage only files this change owns.
2. **Keep it reviewable.** Typical PR ≤300 changed lines; split at ~400. Never mix a refactor, feature, docs rewrite, and contract change. If the outcome sentence needs "and", split the PR.
3. **Link the source of truth.** Open or cite the issue, ADR, or plan. If none exists, open the PR as draft until the intent is written.
4. **Evidence, not adjectives.** The PR body must fill: What / Why / Test plan (exact command, where it ran, result) / Evidence / Contract impact (or "none") / Status (`done`, `draft`, or `plan only`) / Gaps. "Tests pass" without a command is not evidence.
5. **Cross-repo contract?** Name the consumer repo and merge order: consumer tolerance first, producer next, cleanup last (`org-cross-repo-change`).
6. **Human gates remain.** Request the named owner for auth, secrets, CI, migrations, or a large diff. A second human reviews within 48 hours; a green check on an older SHA is not a gate. Merge only when the reviewed head SHA is unchanged, every **BLOCK** is closed, and evidence is in the body. Then remove the worktree and delete the branch.
7. **Aram and language gates.** No foreign cloud or API call on the default path; no secrets or personal data. Tamil is native text in Noto Sans Tamil with no letter-spacing; every user-visible Tamil string is a draft until native review. Child-facing, legal, or data-moving changes name their counsel/security gate in the PR.
