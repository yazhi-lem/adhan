# YAZHI.md — adhan

Status: current · Owner: Valavan K · Verified: 2027-01-02 against `main`
Scope: The open Tamil data and model repository for the **Yazhi (`yzh`) harness**, building the pure-Tamil model and voice model from clean, consented data. This file is the standard identity file; the harness lives in `AGENTS.md`, the detail in `.yazhi/` and `docs/`. This file links, never restates.

## Vision

A pure-Tamil model and voice model that are fully ours — built by the Yazhi harness from licensed and consented data, measured against public gates, and able to run on Yazhi's own premises.

## Mission

- Build and support the Yazhi (`yzh`) harness, with Adhan as its worker (`HARNESS_WORKER=adhan`) and voice as stages inside it (`docs/voice/INDIC_VOICE_PLAN.md`).
- Collect pure-Tamil text and speech data with a licence and consent register, datasheet discipline and F0–F5 foundations green before any training (`docs/voice/FOUNDATIONS.md`).
- Keep the pure-Tamil model architecture, purity gates (P1–P6) and speed budgets (F1–F6) reproducible from documented commands (`docs/strategy/ADHAN_FUSION.md`, `docs/strategy/PURE_AND_FAST_E2E.md`).

## Ownership

| Role | Who / where | Owns |
|---|---|---|
| Federal lead | Valavan K (Adhan, Research 2030 — harness §3; confirm in Linear) | Product outcome, priorities, final goal, scope-change approval |
| Repo owner / reviewer | Adhan federal lead | Harness, CI gates, security-sensitive and contract review |
| Contributors | Pulavars, agents and community contributors | Small focused PRs under `AGENTS.md` |
| Shared workflow | [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) maintainers | Portable skills; link, never copy |
| Consumers / producers | `yazhi-api` (`yzh` harness, `HARNESS_WORKER=adhan`, voice stages); shared `yazhi-skills` | Contract merge order via `org-cross-repo-change` |

## Contribution

Follow the read order below, then the **Clean focused PR contract** in `AGENTS.md`: one outcome per PR, one branch/worktree from `origin/main`, typical ≤300 changed lines (split at ~400), evidence command + result in the PR body, named-owner review within 48 hours, honest gaps.

Use the shared [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) workflow by name: `yazhi-code-orient`, `yazhi-code-frame`, `yazhi-code-design`, `yazhi-code-implement`, `yazhi-code-test`, `yazhi-code-standards`, `yazhi-git`, `yazhi-git-commit`, `yazhi-git-pr`, `yazhi-code-handoff`, `org-healthy-code`, `org-impactful-change`, `org-cross-repo-change`, `yazhi-review`, `tamil-review`, `secure-code-review`. Link them; do not copy their text into this repo.

Repo-specific gates: Tamil is processed by grapheme/akshara, never by byte; no borrowed checkpoint or tokenizer in the product path; purity gates P1–P6 and speed budgets F1–F6 apply before a release claim (`docs/strategy/PURE_AND_FAST_E2E.md`); voice training waits on F0–F5 green, including consent and licence rows (`docs/voice/FOUNDATIONS.md`); no foreign cloud dependency on the default path; no model weights in docs/test PRs.

## Final goals

1. Run the **Yazhi (`yzh`) harness** end to end for Adhan, with Adhan as `HARNESS_WORKER=adhan` and voice stages (SpeechIn/SpeechOut, voice eval, person-normalizer gate) integrated in the same harness.
2. Collect clean, licensed and consented **pure-Tamil text and voice data** whose shards/datasheets pass purity (P1–P6) and foundations (F0–F5) gates before any training run.
3. Prove the **pure-Tamil model and voice model** against the documented purity, speed and eval gates, with reproducible commands and honest capability claims.

## Read order

1. [`YAZHI.md`](./YAZHI.md) (this file) — identity, ownership and structure.
2. [`AGENTS.md`](./AGENTS.md) — harness, hard rules, gate and clean focused PR contract.
3. [`.yazhi/README.md`](./.yazhi/README.md) — repo-specific agent map.
4. [`.yazhi/STRUCTURE.md`](./.yazhi/STRUCTURE.md) — the `.yazhi/` layout standard.
5. [`docs/README.md`](./docs/README.md) — doc index; retired plans live in [`archives/`](./archives/).
6. [`docs/strategy/ADHAN_FUSION.md`](./docs/strategy/ADHAN_FUSION.md) and [`docs/strategy/PURE_AND_FAST_E2E.md`](./docs/strategy/PURE_AND_FAST_E2E.md) — current pure-Tamil model design and gates.
7. [`docs/voice/INDIC_VOICE_PLAN.md`](./docs/voice/INDIC_VOICE_PLAN.md) and [`docs/voice/FOUNDATIONS.md`](./docs/voice/FOUNDATIONS.md) — voice model plan and foundations gate.
8. [`docs/DEV.md`](./docs/DEV.md) and [`README.md`](./README.md) — commands, install and purity gates.

## Structure (`.yazhi/` layout)

| Path | Owns |
|---|---|
| `YAZHI.md` | This identity file: vision, mission, ownership, contribution, final goals, structure |
| `AGENTS.md` | Harness summary: read order, hard rules, repo map, gate, clean focused PR contract |
| `CLAUDE.md` | One line: `@AGENTS.md` |
| `.pi/skills -> ../.yazhi/skills` | Pi project discovery symlink (committed) |
| `.yazhi/README.md` | This repo's internal agent map and doc table |
| `.yazhi/STRUCTURE.md` | The `.yazhi/` layout standard, skill contract and harness |
| `.yazhi/skills/README.md` | Skill index, reading order and maintenance rules |
| `.yazhi/skills/<name>/SKILL.md` | One repo-specific procedure per directory (when present) |
| `docs/README.md` | Current doc index; retired plans live in `archives/` |
| `README.md` | Product direction, install and quick start |

## Skills

No repo-local `.yazhi/skills/<name>/SKILL.md` procedures exist yet. Use the shared [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) catalogue; add a repo-local skill only when the knowledge is specific to this tree and not already owned by `yazhi-skills` (contract in `.yazhi/STRUCTURE.md` §3).

## Cross-repo

- Consumes: public Tamil corpora and benchmark data held in-repo; voice licence register in `docs/voice/LICENCES.md`; no runtime dependency on another Yazhi repo in the default path.
- Produced for: `yazhi-api` (`yzh` harness with `HARNESS_WORKER=adhan`; model and voice stages).
- Shared skills: `yazhi-skills` (portable) — link, do not copy.

## Rules for this file

- `Status` / `Verified` lines are the freshness contract; update them on every PR that changes an invariant, a store, or a gate.
- Specific beats generic: name the real module, test, and command.
- No secrets, prompts, corpus text, or personal data. Link details; do not restate `AGENTS.md`.
