# YZ story plan — Yazh, the voice

Status: proposed — awaiting signature · Owner: Thozhar · Verified: 2026-12-03
Vocabulary: [`NAMING.md`](NAMING.md) · Foundations: [`../voice/FOUNDATIONS.md`](../voice/FOUNDATIONS.md)
Integration: [`AD_STORY_PLAN.md`](AD_STORY_PLAN.md) · Market: [`MARKET_USERS_GROWTH.md`](MARKET_USERS_GROWTH.md)

Yazh is the sense of **hearing and speaking**. Adhan writes; Yazh listens and answers aloud. Every story
below is one capability, one owner, one command that can fail.

**Program exit:** a Tamil voice turn is traceable to one stage, an ambiguous letter or digit becomes a
question rather than a guess, and identifier WER is published beside general WER — never instead of it.

| ID | Story | Owner | Depends | Size | Wave |
|---|---|---|---|---|---|
| **YZ_01** | Voice seams: `SpeechIn` / `SpeechOut` with fake providers | Thozhar | — | M | 1 |
| **YZ_02** | `கேள்` and `ஒலி` as traced stages | Thozhar | YZ_01 | M | 1 |
| **YZ_03** | Persona and register framed by mode, not inferred | Oviya | YZ_02 | M | 2 |
| **YZ_04** | Tamil speech rendering: numbers, dates, letter names, aksharas | Arivu | YZ_01 | M | 2 |
| **YZ_05** | First-audio latency and interruption budget | Uyir | YZ_02 | M | 2 |
| **YZ_06** | Voice eval: identifier WER beside general WER | Arivu | YZ_02, YZ_04 | M | 2–3 |

---

## YZ_01 — Voice seams: `SpeechIn` / `SpeechOut` with fake providers

**Owner:** Thozhar · **Depends:** — · **Foundations:** F1

**Problem.** The repo has no audio path, and the first draft of the voice plan would have pinned
IndicConformer and IndicF5 at call sites. That makes every comparison a fork, and every swap a rewrite.

**Outcome.** Two protocols (`transcribe`, `speak`) with an `AudioRef` carrying digest, rate, duration and
never bytes. A fake provider pair that returns a fixed transcript and a silent clip. Selecting a real
provider is one registry line (`HARNESS_SPEECH_IN=indicconformer|whisper`).

**Scope.** In: protocols, fake providers, registry line, error types. Out: any real model, any stage, any UI.

**Evidence.** `core/harness/README.md` — a stage gets one capability and nothing else; `yzh` §2.3 seams.

**Done.** `python -m eval.voice.run --provider scripted` passes offline; swapping providers changes no code.

**Growth metric.** Number of speech providers a single line can select — the measure of the seam.

---

## YZ_02 — `கேள்` and `ஒலி` as traced stages

**Owner:** Thozhar · **Depends:** YZ_01 · **Foundations:** F2

**Problem.** A voice loop outside `StageRegistry` has no `stage/started`, `model/call`, `stage/completed`
events, so a wrong answer cannot be attributed to listening, normalising, thinking, or speaking.

**Outcome.** `கேள்` at order 0 (audio → transcript + per-token confidence + language evidence) and `ஒலி`
at 11 (final text → spoken form → audio + first-audio latency). Neither optional. New durable events
`audio/received`, `audio/transcribed`, `audio/spoken`, `normalizer/applied` — digests only.

**Scope.** In: two stage providers, events, `derive_trace()` coverage, replay without audio bytes. Out:
persona (YZ_03), rendering (YZ_04), latency tuning (YZ_05).

**Evidence.** `docs/harness/yazhi-harness-yzh.md` §3 event table; `core/harness/session.py` derive-only trace.

**Done.** A voice run's `.yzh.jsonl` replays into twelve stages with per-stage tokens and latency.

**Growth metric.** Share of voice turns whose failure is attributable to exactly one stage.

---

## YZ_03 — Persona and register framed by mode, not inferred

**Owner:** Oviya · **Depends:** YZ_02 · **Foundations:** F6

**Problem.** EVA's French failure is an agent configured female whose verbs said masculine; Hindi adds
verbs that agree with the *addressee*, so an agent can misgender the caller. Tamil adds `நீ / நீங்கள் /
தாங்கள்` and honorific plurals. Adhan has no persona field at all, and inferring one from a name or a voice
is how the failure happens.

**Outcome.** A `persona` block in the pack (`gender: explicit|none`, `register_default`, `honorifics`).
Mode decides register: Agam private and second-person, Puram sourced and respectful. The framed persona is
logged as `persona/framed`. Gender is explicit or absent — never inferred.

**Scope.** In: pack schema, framing function, Tamil agreement probe, `persona/framed` event, register
wording for the voice UI. Out: learned persona, caller-gender inference, voice cloning.

**Evidence.** EVA-Multilingual §"Speaker Gender Agreement"; `docs/harness/yazhi-modes-agam-puram.md` §2.2.

**Done.** Flipping the persona field flips the agreement probe and appears in `persona/framed`; a
`gender: none` run never emits a gendered verb form.

**Growth metric.** Agreement pass rate on the Tamil probe, reported per mode.

---

## YZ_04 — Tamil speech rendering: numbers, dates, letter names, aksharas

**Owner:** Arivu · **Depends:** YZ_01 · **Foundations:** F4

**Problem.** Speech fidelity is the metric that looks small in EVA (−4.0 average) and is significantly low
in 20 of 48 pairs. The cause is not the voice; it is that `₹2,50,000`, `02/12`, `10:30`, `ஏ` and `௧` are
read wrong. Tamil is also an abugida: naive chunking splits a matra from its base and the TTS pronounces a
different word.

**Outcome.** A renderer that turns written text into speakable Tamil: Indian grouping and lakh/crore words,
dates and times, ordinals, decimals, units, letter names, and akshara-safe chunking that never breaks a
base from its matra or pulli. Deterministic, reversible where it must be, tested on fixtures.

**Scope.** In: renderer, chunker, fixtures, CLI. Out: voice selection, prosody, emotion, any language but
Tamil in v1.

**Evidence.** EVA speech fidelity deltas; `docs/architecture/ARCHITECTURE_SWARAM_SLM.md` §1 akshara rule;
`format_inr` in `core/harness/packs.py` as the money precedent.

**Done.** `python -m adhan_slm.normalize.ta --render --fixtures` green; no fixture output contains a
matra-initial or pulli-initial chunk.

**Growth metric.** Speech-fidelity pass rate on numbers/dates/identifiers, reported separately from WER.

---

## YZ_05 — First-audio latency and interruption budget

**Owner:** Uyir · **Depends:** YZ_02 · **Foundations:** F2 (events), F7 (accounting)

**Problem.** A cascade can be correct and still unusable. The plan promises <1.5 s per turn with no
per-stage ceiling, so the budget is a wish. And an agent that cannot be interrupted is not a conversation —
it is a broadcast.

**Outcome.** A measured budget per stage (listen, normalise, think, speak) with p50/p95 in the report;
first-audio under 1.5 s p95 on this box; streaming TTS so the first clause is spoken before the last is
generated; barge-in detection that cancels `ஒலி` and returns to `கேள்`, logged as `audio/interrupted`.
A truncated stage is visible as `stage/truncated`, not as silence.

**Scope.** In: budget, streaming, cancel path, latency report. Out: full duplex, echo cancellation quality,
telephony.

**Evidence.** `pack.json` `voice_max_tokens` (F3) as the ceiling; `stage/truncated` counter already exists.

**Done.** `reports/voice_latency_ta.json` with p50/p95 per stage; a barge-in case cancels and re-listens;
`stage/truncated` appears when the ceiling is forced.

**Growth metric.** Cost per voice turn in ₹ and ms, tracked weekly — the number the market pitch rests on.

---

## YZ_06 — Voice eval: identifier WER beside general WER

**Owner:** Arivu · **Depends:** YZ_02, YZ_04 · **Foundations:** F5

**Problem.** A single WER hides the only number that matters: whether `Datadog` came back as `Datadog`, and
whether the code `A-1-9` stayed a letter, a digit, a digit. EVA shows failures concentrate exactly there.

**Outcome.** Cases for identifier spelling, letter/digit homophones, romanization round-trip, register,
persona gender, code-switch preservation, and truncation. Report gives general WER **and** identifier WER
separately, with ≥3 trials, pass^k beside pass@1, and full provenance (judge version, prompt hash,
transcript digest, audio digest, seed, raw judge output, imperative-string flag).

**Scope.** In: `eval/voice/` under the existing runner, report schema, provenance. Out: publishing Tamil
EVA numbers (that is AD_06), model quality claims from a scripted provider.

**Evidence.** `eval/harness/` golden-case pattern; EVA limitation list (1 trial — do not copy);
`docs/behaviour/ARAM_HARNESS.md` self-judging pattern, which stays a smoke test.

**Done.** `python -m eval.voice.run` exits 0 offline and writes `reports/voice_ta.json` with both WERs and
every provenance field.

**Growth metric.** Identifier WER trend — the one number that predicts whether a voice agent is trusted.

---

## Sign-off

| Field | Value |
|---|---|
| Status | `proposed` — awaiting signature |
| Signer | _name_ |
| Signed on | _YYYY-MM-DD_ |
| Signs | six stories, waves 1–3, and the program exit above |
| Does not sign | a house voice clone (needs its own release), full duplex, any non-Tamil language |
| Signature means | the voice is judged by identifier WER and abstention, not by how natural a demo sounds |
