# Rules — adhan

Status: current · Verified: 2027-01-02 against `main`
Scope: hard rules specific to this tree. Shared PR and skill workflow live in [`pr-contract.md`](./pr-contract.md) and [`skills.md`](./skills.md).

- **Kutty is superseded; do not treat it as current work.** The Qwen3-1.7B fine-tune plan was replaced on 9 Nov 2026 (`docs/strategy/KUTTY_FAST_PATH.md` is historical). Current direction is the **Yazhi (`yzh`) harness** (Adhan is the harness worker, `HARNESS_WORKER=adhan`) and **data collection for the pure-Tamil model and voice model** (`docs/strategy/ADHAN_FUSION.md`, `docs/strategy/PURE_AND_FAST_E2E.md`, `docs/voice/INDIC_VOICE_PLAN.md`). Never reintroduce a borrowed checkpoint or tokenizer as the product path.
- **No claim without a source or an eval.** Cite `docs/reports/`, the datasheet or a reproducible eval command. If a number is not measured, say "I don't know" (`docs/DEV.md`).
- **One segmenter.** Every tokenizer path calls `src/adhan_slm/common/scripts.py`; do not add a second segmenter or duplicate letter table (`docs/DEV.md`).
- **Do not silently re-tokenize packed shards** or reuse vocabularies built before 9 Nov 2026; regenerate the vocab and record removed-doc counts in the shard `datasheet.json` (`docs/DEV.md`).
- **Purity gates run before any release or shard claim.** `adhan-purity` exit 0 is the gate (`docs/DEV.md` §2c).
- **Voice training waits on F0–F5 green**: consent and licence register, SpeechIn/SpeechOut, durable events, pack speech block, normalizer gate, voice eval (`docs/voice/FOUNDATIONS.md`).
- **Local-first.** No new cloud dependency on the default path, no committed API keys or personal data; Tamil is processed by grapheme/akshara, never by byte.
- **No model weights or large generated checkpoints in a docs/test PR.**
