# Voice corpus and model licence register

Status: **empty — blocks ingest (F0)** · Owner: Kaaval (verify) + Arivu (record) · Verified: —

Rule: a row is filled **before** the first byte of a corpus is fetched, and the answer is the one in the
licence text, not the one in the README badge. A repo licence is not a weights licence, and a dataset licence
is not a speaker's consent. Getting this wrong is unrecoverable: trained weights are a derivative work, and a
takedown can unpublish a checkpoint but cannot retract it.

## Corpora

| Source | Used for | Licence claim | Verified by | Verified on | Verdict |
|---|---|---|---|---|---|
| `ai4bharat/IndicTTS` | TTS fine-tune, ASR seed | — | — | — | **pending** |
| `google/fleurs` | ASR eval, light fine-tune | — | — | — | **pending** |
| CommonVoice (ta, te, kn, ml, hi) | accents, robustness | — | — | — | **pending** |
| IndicSUPERB | ASR, audio-text pairs | — | — | — | **pending** |
| Shrutilipi | ASR at scale | — | — | — | **pending** |
| In-house recordings | conversational Tamil, code-switch | — | — | — | **blocked by consent ledger** |

Per-row questions that must be answered in writing, not assumed:

- **IndicTTS** — does the speaker consent cover *commercial* use and *derivative model* training, or only
  research use of the audio?
- **FLEURS** — CC-BY attribution propagates into the model card and into any voice derived from it. Who owns
  that obligation at publish time?
- **CommonVoice** — which version, and does it include withdrawn clips? Pin the release and diff against the
  retraction list.
- **IndicSUPERB / Shrutilipi** — broadcast-derived. Redistribution rights are a separate question from the
  code licence.
- **In-house** — see `FOUNDATIONS.md` F0. No row in `data/voice/consent.jsonl`, no clip.

## Models (weights, not repos)

| Model | Claim | Verified | Note |
|---|---|---|---|
| `ai4bharat/indic-conformer-600m-multilingual` | MIT (stated) | — | confirm the weights, not just the card |
| `ai4bharat/IndicF5` | MIT (stated) | — | zero-shot clone capability — see plan §7 |
| `ai4bharat/indic-parler-tts` | Apache-2.0 (stated) | — | the default voice |
| `openai/whisper-small` | MIT (stated) | — | second ASR provider |

## Derivation note

Any model trained on a corpus above inherits that corpus's obligations. Record the mapping here when a
checkpoint is produced: `checkpoint → corpora → obligations → who signs off`.
