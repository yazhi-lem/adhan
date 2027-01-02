# Map and read order — adhan

Status: current · Verified: 2027-01-02 against `main`

## Read order

1. [`YAZHI.md`](../../YAZHI.md) — identity, ownership and final goals.
2. [`.yazhi/README.md`](../README.md) — index of `.yazhi/dev/` fragments and skills.
3. [`docs/README.md`](../../docs/README.md) — doc index; retired plans live in [`archives/`](../../archives/).
4. [`docs/strategy/ADHAN_FUSION.md`](../../docs/strategy/ADHAN_FUSION.md) and [`docs/strategy/PURE_AND_FAST_E2E.md`](../../docs/strategy/PURE_AND_FAST_E2E.md) — pure-Tamil model design and gates.
5. [`docs/voice/INDIC_VOICE_PLAN.md`](../../docs/voice/INDIC_VOICE_PLAN.md) and [`docs/voice/FOUNDATIONS.md`](../../docs/voice/FOUNDATIONS.md) — voice model plan and foundations gate.
6. [`docs/DEV.md`](../../docs/DEV.md) and [`README.md`](../../README.md) — commands, install and current direction.

## Repo map

| Path | Owns |
|---|---|
| `src/adhan_slm/` | Model, tokenizer, data pipeline, training code |
| `tests/` | Test suite (plus colocated `*_tests.py` modules) |
| `scripts/` | Corpus preparation, CLI entry points, benchmark scripts |
| `data/` | Raw, intermediate and final corpus, eval data |
| `docs/` | Doc index, `DEV.md`, ADRs, reports, behaviour, training, tokenizer |
| `docs/strategy/` | Current direction: Adhan Fusion, pure & fast plan, superseded Kutty record |
| `docs/voice/` | Voice model plan, foundations gate (F0–F5), licence register |
| `skills/` | Repo-local skills pointer |
| `archives/` | Retired plans; do not relink as current |

## Cross-repo

- Consumes: public Tamil corpora and benchmark data held in-repo; voice licence register in `docs/voice/LICENCES.md`; no runtime dependency on another Yazhi repo in the default path.
- Produced for: `yazhi-api` (`yzh` harness with `HARNESS_WORKER=adhan`; model and voice stages).
- Shared skills: `yazhi-skills` (portable) — link, do not copy.
