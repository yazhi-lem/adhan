# AD story plan — Adhan, the text (and the worker that carries the other two)

Status: proposed — awaiting signature · Owner: Arivu · Verified: 2026-12-03 against `main` (bb99d6f)
Companions: [`NAMING.md`](NAMING.md) · [`MARKET_USERS_GROWTH.md`](MARKET_USERS_GROWTH.md) · [`YZ_STORY_PLAN.md`](YZ_STORY_PLAN.md) · [`AM_STORY_PLAN.md`](AM_STORY_PLAN.md) · [`../voice/INDIC_VOICE_PLAN.md`](../voice/INDIC_VOICE_PLAN.md) · [`../voice/FOUNDATIONS.md`](../voice/FOUNDATIONS.md)

Three products, three ID spaces: `AD_` text, `YZ_` voice, `AM_` vision. Adhan owns the harness worker, so
this file also owns the stories that carry voice and vision into a run — they name what they consume instead
of inventing a fourth prefix. The reason is written down in [`NAMING.md`](NAMING.md) §1: **words decide
weight.**

## The program on one page

```
  F0 consent ──┬─ AD_05 growth loop ──────────────┐
  F1 seams ────┼─ AD_03 voice ── YZ_01..03 ──┐   │
  F2 stages ───┤                              ├─ AD_06 public proof
  F3 packs ────┼─ AD_01 worker contract ──────┤   │
  F4 gate ─────┼─ AD_02 normalizer ───────────┘   │
  F5 eval ─────┼─ AD_04 vision ── AM_01..02 ──────┘
  F6–F7 ───────┘
```

Six stories, one program. Each is written to the issue contract: a problem with evidence, an outcome a
reviewer can run, a boundary, and a done condition. Foundations (F0–F7) are the *contracts*; these are the
*work*. Nothing here starts a training run before its foundation is green.

| ID | Story | Owner | Depends on | Size | Wave |
|---|---|---|---|---|---|
| `AD_01` | Adhan as the measured text worker in `yzh` | Arivu | — | M | 1 |
| `AD_02` | Spoken-form gate for Tamil, before any model call | Arivu | — | M | 1 |
| `AD_03` | Voice in a run: wire Yazh's stages into `yzh` | Thozhar | `AD_01`, `AD_02` · consumes `YZ_01`–`YZ_03` | M | 2 |
| `AD_04` | Vision in a run: wire Amudh's stage into `yzh` | Thozhar | `AD_01` · consumes `AM_01`, `AM_02` | M | 2 |
| `AD_05` | Model Growth loop on consented Tamil data | Arivu | `AD_01`, `AD_02` | L | 2–3 |
| `AD_06` | Public proof: Tamil in EVA-Bench + market validation | Kanaku | `AD_03`, `AD_04` | M | 3 |

Wave 1 is CPU-only and unblocks everything. Wave 2 needs a T4 for one task (the adapter in `AD_05`);
Wave 3 needs a decision and a linguist, not compute.

## What "the program is done" means

Signing this plan signs six outcomes, not six intentions:

1. A Tamil answer's cost is **measured**, not estimated, and the packs say `measured`.
2. An ambiguous letter or digit produces a **question**, not a guess, and spends zero tokens.
3. A voice turn is **traceable** to one stage, and its identifier WER is reported beside its general WER.
4. An unread field on a Tamil document is an **abstention** that cites the region it could not read.
5. Every training clip has a **consent row**, and the loader refuses the rest.
6. One Tamil number exists that a **buyer can re-run**, with ≥3 trials and provenance.

If any of those six is missing, the program is not done — no matter how good the demo looked.

---

## AD_01 — Adhan as the measured text worker in `yzh`

**Owner:** Arivu · **Depends:** none · **Size:** M · **Foundations:** F2, F3, F7

**Problem.** `yzh` already calls `HARNESS_WORKER=adhan`, but Adhan has no contract it must honour: no
measured per-stage token budget (`pack.json` still carries a *provisional* ~2.5× Tamil estimate, flagged
unmeasured), no truncation signal, no language expansion beyond Tamil stubs, no accounting. So "Adhan is
the worker" is true in configuration and unproven in behaviour. A customer asking "how many tokens does a
Tamil answer cost?" gets a guess.

**Outcome.**

- Every one of the ten stages has a **measured** `max_tokens` for `ta`, derived from the Swaram tokenizer on
  the eval corpus, replacing the provisional numbers in `data/harness/lang/ta/pack.json`.
- `te`, `kn`, `ml` packs gain `speech: {}` placeholders and validate; `hi` keeps its stub and says so.
- A stage that hits its limit emits `stage/truncated` and increments `yazhi.harness.truncated`.
- One text turn reserves once, settles once, releases on அறம் block/abstain.
- Bits-per-akshara is reported for `adhan-nano` against the classical unigram floor.

**Scope.** In: `adhan_slm/tokenizer` measurement harness, `pack.json` edits, `training/` config for the
token-limit sweep, a `reports/` artifact. Out: new model sizes, new languages' corpora, prompt rewrites
(those are AD_02 and the harness repo).

**Evidence.** `docs/strategy/MULTILINGUAL_SCOPE.md` §1 (0.30–0.37 tok/akshara); `pack.json`
`max_tokens_status: "provisional"`; `core/harness/README.md` "Token limits are config" — Kanivu owes this
measurement and it is a one-file edit once measured.

**Plan.** (1) Sweep the eval corpus through Swaram per stage prompt shape; (2) write measured limits + a
`max_tokens_status: "measured"` row; (3) add the truncation assertion test; (4) publish the bits/akshara
row.

**Done.** `python -m adhan_slm.eval.tokenizer_bench --by-stage --write-packs` writes packs and prints a
table; `pytest -k truncated` passes; `reports/adhan_ta_token_limits.json` exists with the corpus hash.

**Growth metric.** Cost per Tamil answer in tokens — the number the market pitch rests on.

---

## AD_02 — Spoken-form gate for Tamil, before any model call

**Owner:** Arivu · **Depends:** none · **Size:** M · **Foundations:** F4

**Problem.** EVA-Multilingual's three failure classes are all deterministic: a letter read as a digit, a
persona whose verbs disagree with its gender, an identifier mangled across scripts. Adhan has no
normalizer at all, so every one of those becomes a model call that guesses. Worse, an ambiguous `ஒ` / `0` /
`ஓ` currently has no path to a *clarifying question* — the cheapest correct answer.

**Outcome.**

- `adhan_slm/normalize/ta.py`: spoken ↔ written, total and reversible — Tamil digits ௦–௯, letter names,
  dates, times, currency (`₹2,50,000 (2.5 லட்சம்)`), phone grouping, ordinals, decimals.
- **Ambiguity refusal**: when a spoken token could be letter or digit and the outcome depends on it, emit a
  clarification and log it; never guess silently.
- Code-switch preservation: `Datadog`, `match`, `order` inside Tamil survive untouched.
- Romanization round-trip on 50 Tamil names: `ரமேஷ் → Ramesh → ரமேஷ்`.
- ≥200 fixtures, including the three EVA failure shapes as named cases.

**Scope.** In: normalizer + fixtures + CLI. Out: ASR integration (AD_03), transliteration model training,
any language other than Tamil in v1 (hi/te/kn/ml follow as table rows).

**Evidence.** EVA-Multilingual §"Language-Specific Failures" (JA letter/digit, FR gender, HI `Datadog`);
conversation progression −9.0 pts, the cost of not asking.

**Plan.** (1) Fixture set from real Tamil forms + the EVA shapes; (2) implement normalize/refuse/pass;
(3) wire as a zero-token gate that logs `guard/triggered`; (4) wire into `yzh` only after AD_03's seam
exists.

**Done.** `python -m adhan_slm.normalize.ta --fixtures` ≥200 green; one golden case asserts a
zero-model-call clarification; round-trip test green.

**Growth metric.** Identifier fidelity on fixtures — the metric EVA actually punishes.

---

## AD_03 — Voice in a run: wire Yazh's stages into `yzh`

**Owner:** Thozhar · **Depends:** `AD_01`, `AD_02` · **Consumes:** `YZ_01`, `YZ_02`, `YZ_03` · **Size:** M ·
**Foundations:** F2, F7

**Problem.** The first draft of the voice plan built a pipeline *beside* `yzh`. That would have meant no
`stage/started`, no `model/call`, no `derive_trace()` — so "attribute the failure to listening, normalising,
thinking, or speaking" becomes an anecdote, and the 1.5 s budget becomes unmeasurable. The seams and stages
now exist (`YZ_01`, `YZ_02`); nothing yet serves them as one run.

**Outcome.** Configuration, not code, selects the providers:

- `HARNESS_WORKER=adhan`, `HARNESS_SPEECH_IN=indicconformer`, `HARNESS_SPEECH_OUT=indic-parler` — a voice
  query traverses `கேள்` → gate → the ten stages → `ஒலி` and writes the same `.yzh.jsonl` shape as a text
  run, plus the five audio events.
- One reservation per turn covers ASR → stages → TTS; a guard block, an அறம் block, an abstention or a
  failure **releases** it and bills zero.
- 20 scripted calls pass end to end on this box; first-audio latency and identifier WER land in
  `reports/voice_ta.json`.
- In-house audio stays **blocked** until `AD_05`'s consent ledger is green.

**Scope.** In: the served path, provider config, accounting, one end-to-end report. Out: the seams and
stages (`YZ_01`/`YZ_02`), the persona spec (`YZ_03`), speech rendering (`YZ_04`), latency tuning (`YZ_05`),
adapter training (`AD_05`), cloning any voice.

**Evidence.** `docs/harness/yazhi-harness-yzh.md` §2.3 (seams), §3 (events), §11 (credits); EVA Hindi
EVA-X −18, which is why register is served from the pack and not from a prompt.

**Plan.** (1) Provider config + one scripted voice query; (2) events verified by replay; (3) accounting on
the blocked path; (4) the end-to-end report.

**Done.** A real voice query returns audio and writes a log whose `derive_trace()` shows twelve stages; a
blocked voice turn bills zero; `python -m eval.voice.run --provider scripted` is green.

**Growth metric.** Cost per voice turn in ₹ and ms.

---

## AD_04 — Vision in a run: wire Amudh's stage into `yzh`

**Owner:** Thozhar · **Depends:** `AD_01` · **Consumes:** `AM_01`, `AM_02` · **Size:** M ·
**Foundations:** F2 (events)

**Problem.** A vision provider that is imported at the call site cannot be swapped, cannot be refused, and
cannot say "I could not read this line" without the pipeline pretending it did. The user's job is not
"describe this image"; it is "read this Tamil paper and tell me what to do".

**Outcome.**

- `HARNESS_VISION=amudh` selects the provider; `காண்` runs when an image is present and depth is
  `standard` or `deep`, and is skipped — visibly — when it is not.
- The handoff is typed: field, confidence, region, and an explicit `unread` list. Adhan may cite a field;
  it may only ask about an `unread` one.
- The Puram rule is enforced in the run, not in a prompt: a claim about the document with no field citation
  is a faithfulness failure in the trace.
- One end-to-end case: a government notice → an answer whose claims resolve to image regions.

**Scope.** In: provider config, stage ordering by depth, typed handoff, the end-to-end case. Out: the
protocol and stage themselves (`AM_01`), Tamil print reading (`AM_02`), handwriting (`AM_03`), vision evals
(`AM_04`), image generation, form filling.

**Evidence.** `docs/harness/yazhi-harness-yzh.md` §4.1 — retrieved material is untrusted input; EVA's
cross-script identifier failure is the same class: a system completing what it could not read.

**Plan.** (1) Config + fake provider; (2) `காண்` ordering by depth; (3) `unread` propagation into Puram;
(4) the notice case with region citations.

**Done.** An image query cites the region it used; an `unread` field produces an abstention event and no
claim; skipping vision is visible in the trace rather than silent.

**Growth metric.** Citation coverage — share of document-derived claims that point to a region.

---

## AD_05 — Model Growth loop on consented Tamil data

**Owner:** Arivu · **Depends:** AD_01, AD_02 · **Size:** L · **Foundations:** F0, F5

**Problem.** We have 293M tokens of Tamil text and no loop that turns real usage into a better model. Every
attempt to "grow the model" so far has been a corpus expansion, which is a one-way street. Meanwhile the
one irreversible mistake in this plan is collecting a human voice before a deletion path exists — weights
are not a database, and a revocation cannot un-train an adapter.

**Outcome.**

- **F0 green first**: `data/voice/consent.jsonl` + `docs/voice/LICENCES.md`; the loader refuses a clip with
  no row, an unverified minor, or a purpose outside the allowlist.
- Capture: consented runs only, content off by default (`HARNESS_LOG_CONTENT=false`), digests for audio.
- Label: reviewed cases enter `eval/` with a native-speaker sign-off and a judge prompt hash.
- Eval: `reports/growth/<week>.json` — per language, ≥3 trials, pass^k beside pass@1, provenance complete.
- Train: one SFT/adapter run whose datasheet carries corpus, consent refs, fertility, code sha.
- Ship: each ship names the eval row that justified it.
- Adapter (phase 3, T4): 100–300 h Tamil paired speech–text, adapter-only on a frozen encoder, must beat
  the cascade on identifier probes without regressing general WER.

**Scope.** In: consent + licence registers, capture/label/eval/train/ship contracts, weekly growth report,
adapter run. Out: RLHF, discrete audio tokens (written off in the voice plan), training ASR/TTS from
scratch, any unconsented audio.

**Evidence.** `data/final/tawiki_full/datasheet.json` (the pattern to extend: `pii_level`, `pii_stats`,
`code_sha`); `guards/guardianship.py` default-deny admission in `yazhi-api`; Kaaval's critical finding
(no lawful basis, no deletion path).

**Plan.** (1) Registers + loader refusal test; (2) capture from consented `yzh` runs; (3) weekly report
template; (4) adapter on T4 behind the F1 seam; (5) ship one measured delta.

**Done.** `python -m adhan_slm.data.voice_manifest --check` exits 0 on fixtures, non-zero on each refusal
case; `reports/growth/<week>.json` validates against the provenance schema; one adapter checkpoint with a
datasheet naming every corpus and consent ref.

**Growth metric.** Accepted-token yield and pass^k trend, weekly — the loop's output, not its effort.

---

## AD_06 — Public proof: Tamil in EVA-Bench + market validation

**Owner:** Kanaku (market) with Arivu (numbers) · **Depends:** AD_03, AD_04 · **Size:** M · **Wave 3**

**Problem.** We have a defensible claim (3–4× cheaper per Tamil token, offline, abstains) and no public
number that a buyer can check. The only multilingual enterprise voice benchmark has nine languages and
**none of them Dravidian**, so Tamil voice quality is currently unmeasured industry-wide — and the first
party to publish a Tamil number sets the frame.

**Outcome.**

- **Decided before the first number:** upstream the Tamil EVA extension to ServiceNow-AI, or fork it. The
  blog invites language PRs; upstream is better for credibility, a fork is faster. One decision, written.
- Tamil localized scenarios + judge guidance reviewed by a native speaker; DB-integrity tests green.
- Published: per-language deltas with paired-bootstrap intervals, ≥3 trials, provenance complete, pass^k
  beside pass@1 — and the honest limitation paragraph (localized not native, synthetic callers).
- Market validation: 20 interviews across education, civic, health — with the **workaround** as the
  question, not the product; one sourced row per claim in `MARKET_USERS_GROWTH.md` §1.
- One-page positioning that a reviewer cannot falsify in a meeting: "a third of the tokens, on the box you
  own, and it refuses to guess."

**Scope.** In: EVA Tamil localization, judge guidance, publication, interviews, sourcing. Out: paid
marketing, pricing announcements, any claim without a sourced row, comparisons we cannot reproduce.

**Evidence.** EVA blog "Extension to Additional Languages" (tooling + native review + DB-integrity tests);
`MULTILINGUAL_SCOPE.md` §4 (bits-per-akshara as the one publishable metric); EVA limitation list (1 trial
for localized runs — do not copy).

**Plan.** (1) Upstream-vs-fork decision; (2) localize 20 scenarios as a pilot; (3) native review; (4) run
with provenance; (5) publish + interviews in parallel.

**Done.** A public report with reproducible commands, a hash-frozen eval set, and 20 interview notes with
a sourced claim table.

**Growth metric.** External references to the Tamil numbers, and pilot conversations opened per month.

---

## Sequencing, honestly

- **Wave 1 (now, CPU):** AD_01 and AD_02. Both are measurement and determinism; neither needs a GPU,
  neither needs permission, and together they make every later number trustworthy.
- **Wave 2 (needs a T4 for one task):** AD_03 and AD_04 behind fake providers first, so the seams are
  proven before any model is loaded. AD_05's consent gate lands *before* its capture, not after.
- **Wave 3 (needs a decision, not compute):** AD_06. Upstream-vs-fork and described-vs-cloned voice are
  human decisions; both are cheap now and permanent later.

**What we will not do:** start a training run to compensate for a missing contract. Every story above
exists because a contract was missing, and training on top of a missing contract is how a project gets a
checkpoint nobody can defend.

---

## Sign-off

| Field | Value |
|---|---|
| Status | `proposed` — awaiting signature |
| Signer | _name_ |
| Signed on | _YYYY-MM-DD_ |
| Signs | six stories, waves 1–3, and the six outcomes in *What "the program is done" means* |
| Does not sign | GPU budget, publishing Tamil EVA numbers upstream, any voice-cloning release |
| Signature means | the outcomes are the acceptance criteria; a demo is not evidence |
