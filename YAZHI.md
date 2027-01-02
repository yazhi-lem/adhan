# YAZHI.md — adhan

Status: current · Owner: Valavan K · Verified: 2027-01-02 against `main`
Scope: The open Tamil data and model repository for the **Yazhi (`yzh`) harness**, collecting clean data for the pure-Tamil model and voice model. This file is the identity and entry point; details are fragmented under `.yazhi/dev/` and linked from there.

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
| Contributors | Pulavars, agents and community contributors | Small focused PRs under `.yazhi/dev/pr-contract.md` |
| Shared workflow | [`yazhi-skills`](https://github.com/yazhi-lem/yazhi-skills) maintainers | Portable skills; link, never copy |
| Consumers / producers | `yazhi-api` (`yzh` harness, `HARNESS_WORKER=adhan`, voice stages); shared `yazhi-skills` | Contract merge order via `org-cross-repo-change` |

## Contribution

Chain: `AGENTS.md` → `YAZHI.md` → [`.yazhi/README.md`](./.yazhi/README.md) → `.yazhi/dev/`. Do not restate the rules here; follow the fragment that owns the question:

- [`.yazhi/dev/pr-contract.md`](./.yazhi/dev/pr-contract.md) — clean focused PR contract (shared pattern)
- [`.yazhi/dev/skills.md`](./.yazhi/dev/skills.md) — shared `yazhi-skills` workflow (shared pattern)
- [`.yazhi/dev/rules.md`](./.yazhi/dev/rules.md) — repo-specific hard rules
- [`.yazhi/dev/gate.md`](./.yazhi/dev/gate.md) — exact commands and proof
- [`.yazhi/dev/map.md`](./.yazhi/dev/map.md) — repo map, read order and cross-repo contracts
- [`.yazhi/dev/languages.md`](./.yazhi/dev/languages.md) — language policy: C, Rust, Blood (optional) (shared pattern)
- [`.yazhi/dev/autonomy.md`](./.yazhi/dev/autonomy.md) — atomic autonomous growth rules (shared pattern)

Repo-specific rules and commands live in [`.yazhi/dev/rules.md`](./.yazhi/dev/rules.md) and [`.yazhi/dev/gate.md`](./.yazhi/dev/gate.md).

## Final goals

1. Run the **Yazhi (`yzh`) harness** end to end for Adhan, with Adhan as `HARNESS_WORKER=adhan` and voice stages (SpeechIn/SpeechOut, voice eval, normalizer gate) integrated in the same harness.
2. Collect clean, licensed and consented **pure-Tamil text and voice data** whose shards/datasheets pass purity (P1–P6) and foundations (F0–F5) gates before any training run.
3. Prove the **pure-Tamil model and voice model** against the documented purity, speed and eval gates, with reproducible commands and honest capability claims.

## `.yazhi`

Entry map: [`.yazhi/README.md`](./.yazhi/README.md) · layout standard: [`.yazhi/dev/standard.md`](./.yazhi/dev/standard.md).

## Rules for this file

- `Status` / `Verified` lines are the freshness contract; update them on every PR that changes an invariant, a store, or a gate.
- Vision, ownership and final goals are owned by the federal lead; changes need their review.
- No secrets, prompts, corpus text, or personal data.
