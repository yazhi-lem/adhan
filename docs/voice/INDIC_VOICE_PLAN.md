# Native Indic voice for Adhan — research read, review, and plan

Status: proposed · Owner: Arivu · Verified: 2026-12-03 against `main` (bb99d6f)
Foundations gate: [`FOUNDATIONS.md`](FOUNDATIONS.md) · Reviews: [`§11`](#11-review-log)

Sources read: [EVA-Bench Goes Multilingual](https://huggingface.co/blog/ServiceNow-AI/eva-bench-goes-multilingual)
(ServiceNow-AI, 2026-12-02), the `ServiceNow-AI/eva-bench` dataset card (MIT), and the `yzh` harness in
`yazhi-api` (`docs/harness/yazhi-harness-yzh.md`, `core/harness/README.md`,
`docs/harness/yazhi-modes-agam-puram.md`).

---

## 0. TL;DR

1. **EVA-Multilingual is a warning, not a scoreboard.** English rankings do not transfer (Cartesia 0.86 EN
   → 0.32 JA); no system passes more than 12% of scenarios in all nine languages. Any Indic claim we make
   must be measured natively, per language, in pass^k terms.
2. **Indian languages fail on *experience*, not only accuracy.** Hindi EVA-X is 18 points below English
   against German's 6. Register and honorifics are a *text-and-policy* problem — a better TTS cannot buy
   them, and a fine-tune should not have to.
3. **The failures are deterministic.** Letter↔digit homophones, persona-gender agreement, identifiers
   spelled across scripts. All three are a **gate**, not a training run.
4. **No Dravidian language is in the nine.** That gap is our wedge, and it costs linguist time, not compute.
5. **Adhan is not the product; it is the harness's worker.** `yzh` already routes every stage through
   `HARNESS_WORKER=adhan`. Voice is two new stages and four contracts, not a second pipeline beside it.
6. **Nothing trains until F0–F5 are green** — consent register, speech seams, traced stages, pack data,
   normalizer gate, one eval runner. See [`FOUNDATIONS.md`](FOUNDATIONS.md).
7. **No Dravidian language, no audio codec, no GPU on this box** (8 cores, 31 GB RAM, 25 GB free) — so the
   plan is foundations → cascade → adapter, with discrete audio tokens written off, not scheduled.

---

## 1. What EVA-Multilingual measured

**Setup.** 213 enterprise scenarios × 9 languages (en, fr, es, de, hi, it, nl, ja, ko) × 3 domains (airline
CSM, medical HR, ITSM) × 6 systems (4 speech-to-speech, 2 cascaded). **EVA-A** = task completion +
faithfulness + speech fidelity. **EVA-X** = conversation progression + conciseness + turn taking. Plus
multilingual pass@1 and **pass^k** (a scenario counts only if it passes in *every* language).

| Finding | Evidence | Consequence for us |
|---|---|---|
| English rankings don't hold | Cartesia 0.86 EN → 0.32 JA; EVA-X 0.96 → 0.35 KO | Never infer Tamil quality from an English or Hindi number |
| Some languages are much harder | EVA-A −35 (JA), −26 (KO); EVA-X −29 (KO), **−18 (HI)**; German −6 | Hindi, same script and high-resource, still loses 18 on experience. Assume Tamil is worse |
| Metrics fail unevenly | progression −9.0, faithfulness −8.5, task completion −8.3, speech fidelity −4.0, conciseness −2.2, turn taking −0.7 | Speech fidelity is small *on average* but significantly low in 20/48 pairs — that is ASR/TTS normalization of numbers, letters, times |
| Nobody is consistent | best accuracy pass^k 7%; none above 12%; only ElevenAgents holds EVA-X pass^k 71% | pass^k is the ship bar; a demo is pass@1 |
| Failures are concrete | JA letter-vs-digit code; FR masculine verb for a female persona; HI `Datadog` spelled with Hindi letter names → stray `I` | All three are normalizer/policy bugs, not reasoning bugs |

**Failure classes.** (1) letter–digit homophones (`Q`/`9` = `kyū`); (2) speaker-gender agreement — Hindi adds
the harder case, verbs agreeing with the *addressee*, so the agent can misgender the caller; (3) spelled
identifiers across scripts, where ordinary Hindi–English mixing is *not* penalised because code-switching is
correct behaviour.

**Limitations that shape our method.** Localized, not native scenarios; synthetic callers; LLM judges weaker
outside English; **one trial** for localized runs vs three for English. So: per-language deltas with paired
bootstrap intervals, ≥3 trials, and a native-speaker review as a gate — not a footnote.

**Release note.** The blog announces EVA-Multilingual and repository tooling to add languages (localized
caller names/greetings, ASR-normalization and user-simulator configs, language-aware judge guidance). As of
this writing the HF dataset still ships only the four English `data/eva_bench_*.jsonl` files — the
multilingual splits appear to live behind the project site. **Verify before planning around it.**

---

## 2. What this changes for Adhan

Adhan today: 32k Swaram vocab, 0.30–0.37 tokens/akshara, 100% lossless, 293M Tamil tokens, 8M-param nano,
JAX/Flax, MLflow. No audio path at all (`asr|tts|audio|whisper|vocoder` matches only red-team prompts and
corpus docs).

| EVA failure class | Adhan-side cause | Workstream |
|---|---|---|
| Letter/digit homophones | tokenizer keeps `௧`/`1`/`ஒன்று`/`ஒ` distinct; nothing maps *spoken* → written | **normalizer gate** (F4) |
| Persona gender agreement | no persona/gender field anywhere | **pack `persona`** (F3, F6) |
| Formality register | `நீ / நீங்கள் / தாங்கள்` absent from objective and data | **mode frame** (F6) + SFT data |
| Cross-script identifiers | byte fallback is lossless but not *canonical* | romanization round-trip tests (F4) |
| Code-switch | Phase B of `MULTILINGUAL_SCOPE.md` | first-class path, never an error |
| Speech fidelity | no audio path | `SpeechIn`/`SpeechOut` (F1) |

Two structural opportunities: **the nine contain no Dravidian language**, and **experience is where Indic
loses** — which is a policy-and-data problem we can actually win on CPU-scale work.

---

## 3. Where this lives: inside `yzh`, not beside it

`yzh` is the harness: ten Tamil stages, a `StageRegistry` seam, an append-only `.yzh.jsonl` event log from
which the trace is *derived*, a deterministic guard before any model call, language packs as **data**, and
Agam/Puram as the mode frame. Adhan is `HARNESS_WORKER=adhan` — one replaceable part.

So the voice path is:

```
audio → கேள் (Listen) → normalizer gate → ஆய்வு … சொல் (the ten) → ஒலி (Voice) → audio
         │                  │                                        │
         └─ audio/transcribed  normalizer/applied / guard/triggered    └─ audio/spoken
```

- **Two stages, at the edges, neither optional** — `கேள்` and `ஒலி` registered like any other stage, so
  `stage/started`, `model/call`, `stage/completed`, tokens and latency are already durable.
- **The normalizer is a gate** (`guard/triggered`, zero tokens) — it can refuse an ambiguous letter/digit
  and ask, which is what EVA says agents fail to do.
- **Persona and register are data** — a `persona` block in the pack plus the mode, never inferred, never
  learned into weights. Gender is explicit or absent; that single field is the French failure fixed.
- **Speech is a capability, not an import** — `SpeechIn`/`SpeechOut` protocols, so IndicConformer vs Whisper
  and IndicF5 vs Indic-Parler are registry lines.
- **One eval runner** — `eval/voice/` under the shape `eval/harness/` already has: golden cases, scripted
  provider, offline, CI.
- **One meter** — a voice turn reserves once, settles once, releases on block/abstain.

Anything that cannot be traced through `StageRegistry` and the event log does not ship.

---

## 4. Architecture, in ship order

### L0 — Cascaded, through the harness (ship first)

`கேள்` → normalizer gate → the ten stages (`adhan-nano`) → `ஒலி`.

- **ASR:** `ai4bharat/indic-conformer-600m-multilingual` (MIT, 22 Indic languages, ONNX encoder + per-language
  joint decoders, streaming-capable). Second provider: `whisper-small` on Tamil. FLEURS-ta as the sanity set.
- **TTS:** `ai4bharat/IndicF5` (MIT, zero-shot from a reference clip) to reach a demo fast;
  `ai4bharat/indic-parler-tts` (Apache-2.0, text-described voice) when we need **register control** — which is
  what EVA-X measures. Default to the described voice; cloning is an exception with a release on file (§7).
- **Why first:** no model surgery, every failure attributable to one seam, and the seams are exactly where
  EVA says errors live.

### L1 — Speech adapter (the affordable "native" step)

Frozen audio encoder (IndicConformer encoder or Whisper-tiny) → projector → Adhan decoder; adapter-only
first, LoRA after. This is the Qwen-Audio/SALMONN recipe: the model *reads* audio in its own akshara space
instead of through a transcript string.

- Gate: L0 end-to-end green, F0–F5 green, and ≥100 h Tamil paired speech–text with clean transcripts and a
  consent row per clip.
- Compute: **T4**, 1–3 days adapter-only on 100–300 h.

### L2 — Discrete audio tokens (written off, not scheduled)

Mimi/WavTokenizer at 12.5–25 Hz interleaved with aksharas, Moshi-style. The arithmetic is the argument
against: 25 tok/s = **90k tokens per audio hour**, so 1,000 h ≈ 90M tokens — a third of our entire text
corpus, for one language, before any pairing. GPU-days to GPU-weeks.

**Decision:** no stage row, no compute class, no TL;DR bullet. Revisit only if L1 shows the cascade is the
real ceiling. `tokens_per_audio_second` stays `0` in every pack until then.

---

## 5. The unglamorous part that decides quality

EVA's failures are normalization bugs wearing costumes. Build the gate first, on CPU, with fixtures:

| Direction | Cases |
|---|---|
| Speech → text | letter names vs digits (`௧`/`1`/`ஒ`), Tamil digits ௦–௯, dates, times, currency (`₹1,200` → `ஆயிரத்து இருநூறு ரூபாய்`), phone grouping, ordinals, decimals |
| Text → speech | the inverse, plus `km/kg/GB`, and English loanwords that must stay English |
| Identifiers | caller-spelled codes carried to a backend field **unmodified**; `ரமேஷ்` → `Ramesh` → `ரமேஷ்` |
| Code-switch | Tamil matrix + English spans preserved; never "translated" |
| Register | `நீ` / `நீங்கள்` / `தாங்கள்`, honorific plural, verb agreement with the persona's gender |

Deterministic, testable, and the only workstream that improves every EVA-A and EVA-X metric without touching
weights.

---

## 6. Data

**Text (CPU-bound).** `indic_akshara.py` already implements the abugida rule for ten scripts — a new script is
a table row. Phase C/D of `MULTILINGUAL_SCOPE.md` stands, with one added constraint: te/kn/ml text must be
paired with *speech* sources, not only crawled text.

**Speech — licence row in `docs/voice/LICENCES.md` before ingest, consent row before training.**

| Source | Use | Verify first |
|---|---|---|
| `ai4bharat/IndicTTS` (ta/te/kn/ml/hi) | TTS fine-tune, ASR seed | speaker consent + commercial clause, not just repo licence |
| `google/fleurs` | ASR eval + light fine-tune | CC-BY attribution propagates into model card and any derived voice |
| CommonVoice | accents, robustness | pin version; diff against withdrawn clips |
| IndicSUPERB / Shrutilipi | ASR + audio-text at scale | broadcast-derived: redistribution rights ≠ code licence |
| In-house (Illakiya/Yazh users) | conversational Tamil, code-switch | **blocked by F0** — consent, age, retention, unlinkability |

**Hours, honestly:** L0 needs none of ours. L1 adapter 100–300 h. A house voice 5–20 h single speaker (and
that is a clone kit — see §7). L2: 1,000 h+ before it is not a toy.

---

## 7. Voice identity, and what it is allowed to be

The persona is where Tamil poetics and the security review meet, so it is specified once, in data:

- **Agam** (private): second person, no citations, warm; `நீ` only where the bond warrants it.
- **Puram** (public): sourced, abstains without evidence, `நீங்கள்` / `தாங்கள்` by default.
- **Gender: explicit or absent.** Never inferred from a name, a voice, or a caller.
- **The default voice is described, not cloned** — Indic-Parler, Apache-2.0. Cloning an identifiable person
  requires a signed, revocable release naming the *training* use; public figures, actors, newsreaders, and
  anyone whose audio came from FLEURS/CommonVoice/Shrutilipi are out. No reference clip ships in a model card.

This is not decoration. EVA-X is the metric Indic loses by 18 points, and every item above is a lever on it
that costs a config edit rather than a fine-tune.

---

## 8. Stages, gates, compute

| Stage | Work | Compute | Gate to continue |
|---|---|---|---|
| **S0** | F0–F5: consent register, speech protocols, traced stages, pack speech block, normalizer gate, one eval runner | CPU | all six green by command, not by claim |
| **S1** | Cascaded loop through the harness, streaming, <1.5 s/turn on this box | CPU | 20 scripted calls pass; identifier WER reported separately from general WER |
| **S2** | F6–F7: persona/mode frame, voice-turn accounting | CPU | agreement probe flips with the persona field; a blocked turn bills zero |
| **S3** | Extend EVA-Bench with Tamil — **after** the event log and metric schema exist | CPU + linguist | 3 trials, paired-bootstrap intervals, provenance complete; upstream-vs-fork decided *before* the first number |
| **S4** | Indic text expansion: te/kn/ml shared akshara slots, hi via Aksharam | CPU (pretrain on GPU) | cross-lingual bits-per-akshara beats monolingual-only |
| **S5** | L1 adapter on frozen encoder | T4 | beats the S1 cascade on identifier probes without regressing general WER |

S0–S4 are CPU and linguist work and start now, in that order, with no hardware purchase.

**Mapping to the story plan.** The stages above are the *build order*; the stories are the *unit of work*.
They must not drift apart:

| Stage | Delivered by |
|---|---|
| S0 (F0–F5) | `AD_01` (packs, truncation), `AD_02` (normalizer gate), `AD_05` (consent, eval) |
| S1 cascade | `AD_03` (wire `YZ_01`–`YZ_03` into a run) |
| S2 (F6–F7) | `YZ_03` (persona), `AD_03` (accounting) |
| S3 Tamil EVA | `AD_06` |
| S4 Indic text | `AD_01` (packs) + Phase C/D of `../strategy/MULTILINGUAL_SCOPE.md` |
| S5 adapter | `AD_05` phase 3 |

A stage with no story is a plan nobody owns; a story with no stage is work with no place in the sequence.

---

## 9. What we will report

- **Per-language, never averaged away** — deltas vs English with paired-bootstrap intervals, the EVA method
  minus the pretence. Adhan's `run_eval` (Thirukkural, sandhi, morphology, kid prompts) stays as the text
  floor.
- **pass^k, not pass@1** — EVA's best accuracy pass^k is 7%. State the ship bar in pass^k or ship something
  that works one time in three.
- **Speech metrics:** general WER *and* identifier WER (letters, digits, codes, romanized names) separately;
  register/gender-agreement pass rate; code-switch preservation rate; first-audio latency.
- **The audio analogue of bits-per-akshara:** tokens per audio-second at fixed quality, bits per second for
  any codec — same discipline that made the token-tax claim defensible.
- **Provenance per trial** (F5): judge model + version, judge prompt SHA-256, transcript SHA-256, audio
  digest, k, seed, raw judge output, imperative-string flag. No self-judging in published numbers.
- **≥3 trials.** EVA's localized runs used 1 — do not copy that.

---

## 10. Risks and non-goals

- **Risks.** Tokenizer advantage ≠ voice quality (the same trap as `MULTILINGUAL_SCOPE.md` §6). A cascade
  hides errors at seams — mitigate by instrumenting each seam, not by hoping. Synthetic-caller evaluation
  overstates us. Judge reliability in Tamil is unproven. And the one unrecoverable mistake is collecting
  audio before the consent ledger exists: weights are not a database, so a revocation cannot un-train a
  voice.
- **Non-goals.** Beating frontier voice agents at general conversation. Full-duplex barge-in before S5.
  Tonal/RTL coverage. Training ASR or TTS from scratch — we consume MIT/Apache checkpoints and spend our
  compute on the seams and on Tamil data. A voice pipeline outside `StageRegistry`.

---

## 11. Review log

Two read-only reviews ran against the first draft of this plan; both changed it.

**Vajra (architecture).** Eight findings, all accepted (finding numbers below, not foundation numbers). The
plan was building a parallel stack beside `yzh` (1) — fixed by §3. The normalizer was a string munger, not a
gate (2) — now F4. It proposed a second language registry (3) — now pack data, F3. Voice stages had no token
ceilings or truncation events (4) — now `voice_max_tokens`. ASR/TTS were pinned at call sites (5) — now
`SpeechIn`/`SpeechOut`. Agam/Puram was unused even though the plan itself said register is a policy problem
(6) — now §7 + F6. The eval harness was duplicated (7) — now `eval/voice/` under the existing runner. Credits
were unmetered (8) — now F7.
**Deleted as premature:** L2/S6 discrete audio tokens, S3 "extend EVA-Bench" as a stage (demoted behind the
event log and metric schema), and S1's standalone voice harness.

**Kaaval (security/privacy).** One critical, two high, two medium. Critical: no lawful basis, retention, or
deletion path before a single second of audio — now F0, and F0 blocks collection *and* S5. High: TTS cloning
of a real person — now §7, default described voice, release required. High: judge-prompt injection and eval
poisoning, plus the existing self-judging pattern in `ARAM_HARNESS.md` — now F5 provenance rules and a ban on
self-judging in published numbers. Medium: licence traps (repo licence ≠ weights licence) — now
`docs/voice/LICENCES.md` before ingest. Medium: the three hardest-to-reverse decisions — collection order
(F0 first), the voice identity (§7), and publishing Tamil EVA-Bench upstream vs fork (§8 S3, decided before
the first number).

---

## 12. Open questions

1. **Upstream or fork** the Tamil EVA extension? The blog invites language PRs; upstream is better for
   credibility, a fork is faster. Decide before the first published number.
2. **Which voice is the Adhan voice** — described (revocable) or cloned (identity rights, permanently)? §7
   defaults to described; a clone needs a named release.
3. **Is Illakiya a lawful speech channel?** Consent, age verification, PII, and retention must answer before
   one recording — F0 is the gate, not a later ticket.
4. **Who measures the Swaram token limits?** `pack.json` still carries a provisional ~2.5× Tamil estimate
   flagged as unmeasured; a wrong number is paid silently in latency and truncation.
5. **Where does the T4 for S5 come from?** Colab is enough for adapter-only; anything beyond is a budget
   decision, not an engineering one.
