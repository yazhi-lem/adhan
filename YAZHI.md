# YAZHI.md — adhan

Status: current · Owner: Valavan K · Verified: 2027-01-02 against `main`
Scope: The open Tamil-first SLM repository: two tracks, product **Kutty** and research **Swaram / `adhan-nano`**. This file is the standard identity file; the harness lives in `AGENTS.md`, the detail in `.yazhi/` and `docs/`. This file links, never restates.

## Vision

A Tamil-first small language model that is honestly measured, reproducible from public data, and sovereign enough to run on Yazhi's own premises.

## Mission

- Build and document the Kutty product track and the Swaram / `adhan-nano` research track without conflating them.
- Keep corpus preparation, tokenization, training and evaluation reproducible from documented commands and purity gates.
- Publish claims only with an eval, a datasheet, or a cited source; say "I don't know" otherwise.

## Ownership

| Role | Who / where | Owns |
|---|---|---|
| Federal lead | Valavan K (Adhan, Research 2030 — harness §3; confirm in Linear) | Product outcome, priorities, final goal, scope-change approval |
| Repo owner / reviewer | Adhan federal lead | Harness, CI gates, security-sensitive and contract review |
| Contributors | Pulavars, agents and community contributors | Small focused PRs under `AGENTS.md` |
| Shared workflow | [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) maintainers | Portable skills; link, never copy |
| Consumers / producers | `yazhi-api` (model serving/inference); shared `yazhi-skills` | Contract merge order via `org-cross-repo-change` |

## Contribution

Follow the read order below, then the **Clean focused PR contract** in `AGENTS.md`: one outcome per PR, one branch/worktree from `origin/main`, typical ≤300 changed lines (split at ~400), evidence command + result in the PR body, named-owner review within 48 hours, honest gaps.

Use the shared [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) workflow by name: `yazhi-code-orient`, `yazhi-code-frame`, `yazhi-code-design`, `yazhi-code-implement`, `yazhi-code-test`, `yazhi-code-standards`, `yazhi-git`, `yazhi-git-commit`, `yazhi-git-pr`, `yazhi-code-handoff`, `org-healthy-code`, `org-impactful-change`, `org-cross-repo-change`, `yazhi-review`, `tamil-review`, `secure-code-review`. Link them; do not copy their text into this repo.

Tamil is processed by grapheme/akshara, never by byte; two tracks stay separate; purity and eval gates in `docs/DEV.md`; no foreign cloud dependency on the default path; no model weights in docs/test PRs.

1. Ship Kutty as the product Tamil SLM served through `yazhi-api`, with reproducible evals and honest capability bars.
2. Resolve the Swaram / `adhan-nano` research track into a measured verdict rather than a marketing claim.
3. Keep the corpus, tokenizer, purity gates and benchmarks reproducible from one documented command set so every release claim is verifiable.

## Read order

1. [`YAZHI.md`](./YAZHI.md) (this file) — identity, ownership and structure.
2. [`AGENTS.md`](./AGENTS.md) — harness, hard rules, gate and clean focused PR contract.
3. [`.yazhi/README.md`](./.yazhi/README.md) — repo-specific agent map.
4. [`.yazhi/STRUCTURE.md`](./.yazhi/STRUCTURE.md) — the `.yazhi/` layout standard.
5. [`docs/README.md`](./docs/README.md) — doc index; retired plans live in [`archives/`](./archives/).
6. [`README.md`](./README.md) and [`docs/DEV.md`](./docs/DEV.md) — tracks, install, commands and purity gates.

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
| `README.md` | Product overview, install and quick start |

## Skills

No repo-local `.yazhi/skills/<name>/SKILL.md` procedures exist yet. Use the shared [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) catalogue; add a repo-local skill only when the knowledge is specific to this tree and not already owned by `yazhi-skills` (contract in `.yazhi/STRUCTURE.md` §3).

## Cross-repo

- Consumes: public Tamil corpora and benchmark data held in-repo; no runtime dependency on another Yazhi repo in the default path.
- Produced for: `yazhi-api` (model checkpoints/serving through workers); Yazhi product agents consume the Adhan model.
- Shared skills: `yazhi-skills` (portable) — link, do not copy.

## Rules for this file

- `Status` / `Verified` lines are the freshness contract; update them on every PR that changes an invariant, a store, or a gate.
- Specific beats generic: name the real module, test, and command.
- No secrets, prompts, corpus text, or personal data. Link details; do not restate `AGENTS.md`.
