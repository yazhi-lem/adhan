# Foundations before training — the gate checklist

Status: proposed · Owner: Arivu (contracts) + maintainers (seams) + Kaaval (F0) · Verified: 2026-12-03

Rule: **no training run starts — text or speech — until F0–F5 are green.** F6–F7 land during S2.
A foundation is green when the done condition is a command whose output someone else can re-run,
not a paragraph saying it works.

| # | Contract | Delivered by | Blocks | Green when |
|---|---|---|---|---|
| **F0** | Consent + licence register | `AD_05` | **any audio collection**, S5 | loader refuses a clip with no register row; licence row exists per corpus |
| **F1** | `SpeechIn` / `SpeechOut` protocols | `YZ_01` | S2, S5 | fake providers pass a golden case offline; ASR/TTS swap is one registry line |
| **F2** | Voice stages in `StageRegistry` + durable events | `YZ_02`, `AD_03` | S2 | a voice run's `.yzh.jsonl` yields per-stage tokens/latency/audio digest via `derive_trace()` |
| **F3** | `pack.json` speech block | `AD_01` | S2, S4 | ta/te/kn/ml/hi packs validate; a test fires `stage/truncated` on a voice stage |
| **F4** | Spoken-form normalizer as a **gate** | `AD_02` | S2 | ≥200 fixtures green; one case proves `guard/triggered` with **zero** model calls |
| **F5** | Voice eval under the existing runner | `YZ_06`, `AM_04` | S3 | `python -m eval.voice.run` passes offline; provenance fields asserted |
| **F6** | Persona / mode frame | `YZ_03` | after S2 | one persona field reaches Expression and flips a Tamil agreement probe |
| **F7** | Voice-turn accounting | `AD_03` | after S2 | one reservation per turn across ASR→TTS; zero charge on block/abstain |

---

## F0 — Consent and licence register (Kaaval's critical finding)

**The failure it prevents.** We collect in-house Tamil conversational audio, fine-tune an adapter on it,
and a speaker revokes. Weights are not a database: there is no row to delete, and the speaker stays
biometrically linkable in the checkpoint forever. This is the one mistake in this plan that cannot be
repaired by a later commit.

**Artifact.** `data/voice/consent.jsonl` — one row per clip, mirroring the datasheet discipline the text
corpus already uses (`datasheet.json` carries `pii_level` / `pii_stats`; audio needs the same shape):

```json
{"clip_id":"…","speaker_uuid":"…","consent_ref":"…","consent_version":"v1",
 "purpose":["asr_training"],"captured_at":"…","delete_by":"…","age_verified":true,
 "audio_sha256":"…","transcript_sha256":"…"}
```

**Rules the loader enforces.**

- No row → refuse the clip. No row, no training.
- `purpose` never includes `voice_cloning` unless a separate signed release names it.
- `age_verified: false` → refuse. Illakiya and Yazh users are not age-verified; their audio is not a
  corpus until it is.
- Raw audio deleted within 90 days of transcript acceptance; `delete_by` is a date, not an intention.
- Speaker unlinkability: no name, phone, or device id in filenames, manifests, or MLflow params.

**Licence register.** `docs/voice/LICENCES.md`, one row per corpus, filled **before** ingest:
IndicTTS (speaker consent + commercial clause, not just repo licence), FLEURS (CC-BY attribution
propagates into model card and any derived voice), CommonVoice (pin version, diff against retractions),
IndicSUPERB / Shrutilipi (broadcast-derived — redistribution rights are separate from the code licence),
IndicConformer / IndicF5 / Indic-Parler (confirm the **weights** carry MIT/MIT/Apache, not just the repo).
A wrong licence row is a checkpoint we cannot retract, only unpublish.

**Done condition.** `python -m adhan_slm.data.voice_manifest --check data/voice/consent.jsonl` exits 0 on
the fixture set and non-zero on a clip with no row, an unverified minor, or a purpose outside the allowlist.

---

## F1 — `SpeechIn` / `SpeechOut` protocols

**The failure it prevents.** `IndicConformer` pinned in a script, `whisper-small` as a "fallback" branch,
`IndicF5` imported at the call site: three forks that cannot be swapped, and a voice pipeline that cannot
be measured against another. The harness already has the answer — a stage gets one capability
(`ThoughtModel`) and nothing else. Speech deserves the same treatment.

```python
class SpeechIn(Protocol):      # audio bytes -> text + timing + confidence
    async def transcribe(self, audio: AudioRef, language: str) -> Transcript: ...

class SpeechOut(Protocol):     # text + register + persona -> audio
    async def speak(self, text: str, *, language: str, register: Register,
                    persona: Persona) -> AudioRef: ...
```

`AudioRef` carries a digest, sample rate, duration, and **never** the bytes in a log.

**Done condition.** `python -m eval.voice.run --provider scripted` passes with a fake `SpeechIn` that
returns a fixed transcript and a fake `SpeechOut` that returns a silent clip; changing
`HARNESS_SPEECH_IN=indicconformer|whisper` is one registry line, not a diff.

---

## F2 — Voice stages in `StageRegistry`, durable events

**The failure it prevents.** A voice loop beside `yzh` has no `stage/started`, `model/call`,
`stage/completed` events — so "attribute every failure to ASR, normalizer, Adhan, or TTS" becomes an
anecdote, and the 1.5 s budget becomes unmeasurable.

Two stages join the ten, at the edges, and neither is allowed to be optional:

| Order | Tamil | English | Contract |
|---|---|---|---|
| 0 | கேள் | Listen | audio → transcript + per-token confidence + language/register evidence |
| 11 | ஒலி | Voice | final text → spoken form → audio; returns duration and first-audio latency |

New durable events (additive — no `session.py` fork): `audio/received` (digest, duration, sample rate),
`audio/transcribed` (transcript digest, WER-relevant spans), `audio/spoken` (duration, first-audio ms),
`normalizer/applied` (which rules fired), `persona/framed` (gender, register, honorific).

**Done condition.** A voice run writes a `.yzh.jsonl` whose `derive_trace()` shows the eleven/twelve
stages with per-stage tokens and latency, and `load_session()` replays it without the audio bytes.

---

## F3 — `pack.json` gets a `speech` block (data, not code)

**The failure it prevents.** A second registry of scripts, numerals, and token budgets living in
`adhan_slm/` while `data/harness/lang/<code>/pack.json` already owns script ranges, number words,
`thinks_natively`, and per-stage `max_tokens` (provisional, ~2.5× English, explicitly flagged as
*unmeasured* — Kanivu owes the Swaram measurement).

```json
"speech": {
  "tokens_per_audio_second": 0,
  "voice_max_tokens": {"kel": 400, "oli": 900},
  "spoken_forms": {"digits": true, "letter_names": true, "currency": "inr"},
  "persona": {"gender": "explicit", "register_default": "respectful",
              "honorifics": ["நீ", "நீங்கள்", "தாங்கள்"]}
}
```

`tokens_per_audio_second` stays `0` until we have an audio codec; a field that lies is worse than an
absent one. Adding Telugu voice is a directory, as with text.

**Done condition.** Packs for ta/te/kn/ml/hi load and validate; a test forces a voice stage past its
`voice_max_tokens` and asserts a `stage/truncated` event plus the `yazhi.harness.truncated` counter.

---

## F4 — The normalizer is a gate, not a string munger

**The failure it prevents.** EVA's three failure classes (letter↔digit, gender agreement, identifiers
across scripts) are deterministic bugs. A normalizer that only rewrites text spends tokens on a
misunderstanding it could have refused. `yzh`'s pattern is a zero-token gate that logs
`guard/triggered` — that is where an ambiguous `ஒ` / `0` / `ஓ` belongs.

Three behaviours, in order:

1. **Normalize** — deterministic, total, reversible: Tamil digits ௦–௯, letter names, dates, times,
   currency (`₹2,50,000 (2.5 லட்சம்)`), phone grouping, romanization round-trip.
2. **Refuse** — when a spoken token is genuinely ambiguous and the outcome depends on it, emit a
   clarification instead of guessing, and log it. EVA's conversation-progression loss (−9.0) is exactly
   the cost of not doing this.
3. **Pass** — code-switch spans are *correct*: `Datadog` and `match` inside Tamil are not errors and must
   survive normalisation untouched.

**Done condition.** `python -m adhan_slm.normalize.ta --fixtures` ≥200 green; one golden case asserts a
zero-model-call clarification on an ambiguous letter/digit; romanization round-trips exactly on 50 names.

---

## F5 — Voice eval under the runner that already exists

**The failure it prevents.** Two eval runners, two truths. `eval/harness/` already runs offline with a
scripted provider and asserts stage order, block behaviour, and *that no model call happened*.

So: `eval/voice/cases_ta.json` + `eval/voice/run.py` under the same runner shape, with cases for
identifier spelling, register, persona gender, code-switch preservation, and truncation.

**Provenance, per trial (Kaaval).** Judge model + version, judge prompt SHA-256, transcript SHA-256,
audio SHA-256 (digest only, never bytes), k trials, seed, raw judge output before parsing, and a flag when
the judge text contains imperative strings. Judge input is delimited as **data, never instructions**; a
second judge adjudicates disagreement; the eval-set hash is frozen before any number is published. And no
self-judging: `ARAM_HARNESS.md` already runs Adhan-mini judging Adhan-nano — that stays a smoke test,
never a published score.

**Done condition.** `python -m eval.voice.run --provider scripted` exits 0 offline, and the JSON report
carries every provenance field above.

---

## F6 — Persona and mode frame (after S2)

Register, gender, and honorifics are decided **deterministically from the pack and the mode**, then passed
to Expression — not learned into weights and not left to a TTS preset.

- **Agam** (private): second person, no citations, `நீ` when the bond warrants it.
- **Puram** (public): sourced, abstains without evidence, `நீங்கள்` / `தாங்கள்` by default.
- **Gender is explicit or absent.** Never inferred. EVA's French failure is an agent whose persona said
  female and whose verbs said masculine; the fix is one field, not a fine-tune.

**Done condition.** A Tamil agreement probe flips when the persona field flips, and the flip appears in
`persona/framed`.

---

## F7 — Voice-turn accounting (after S2)

One voice turn is ASR + ten stages + TTS. It reserves once, settles once, and **releases** — never
charges — on a guard block, an அறம் block, an abstention, or a failure. Per-stage tokens stay in the audit
trace. No second meter.

**Done condition.** A blocked voice turn bills zero and still logs the reservation release.

---

## What we deliberately do not build

- A second language registry, a second eval runner, a second event log.
- Discrete audio tokens before F1–F5 are green (see plan §4 L2).
- A voice pipeline outside `StageRegistry`. If it cannot be traced, it cannot be shipped.
