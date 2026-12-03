# AM story plan — Amudh, the vision

Status: proposed — awaiting signature · Owner: Thozhar · Verified: 2026-12-03
Vocabulary: [`NAMING.md`](NAMING.md) · Foundations: [`../voice/FOUNDATIONS.md`](../voice/FOUNDATIONS.md)
Integration: [`AD_STORY_PLAN.md`](AD_STORY_PLAN.md) · Market: [`MARKET_USERS_GROWTH.md`](MARKET_USERS_GROWTH.md)

Amudh is the sense of **seeing Tamil**. Not "describe this image" — read the notice in a citizen's hand, the
form on a clinic desk, the page in a textbook, the handwriting on a receipt. Adhan writes; Yazh speaks;
Amudh reads the paper.

The discipline is the same as the normalizer gate: **an unread field is an abstention, not a guess.**

**Program exit:** every document-derived claim cites a region, every unread field produces an abstention
that the user can see, and field accuracy is always reported beside the refusal rate that produced it.

| ID | Story | Owner | Depends | Size | Wave |
|---|---|---|---|---|---|
| **AM_01** | `ImageIn` seam, `காண்` stage, per-region provenance | Thozhar | — | M | 1 |
| **AM_02** | Tamil print reading: forms, notices, receipts | Arivu | AM_01 | L | 2 |
| **AM_03** | Handwriting and degraded scans: confidence before fluency | Arivu | AM_01 | L | 2 |
| **AM_04** | Vision eval: field accuracy beside refusal rate | Arivu | AM_02 | M | 3 |
| **AM_05** | Document → structured handoff to Adhan | Thozhar | AM_02 | M | 3 |

---

## AM_01 — `ImageIn` seam, `காண்` stage, per-region provenance

**Owner:** Thozhar · **Depends:** — · **Foundations:** F1 (pattern), F2 (events)

**Problem.** Amudh is our vision, and today it has no seam. Without one it becomes an import inside Adhan's
call path: unswappable, untraceable, and unable to say "I could not read this line" without the whole
pipeline pretending it did.

**Outcome.** An `ImageIn` protocol shaped like `SpeechIn`: bytes + digest in, regions with text and
confidence out. One stage `காண்` before `ஆய்வு`, optional by depth — vision is expensive and must be asked
for. Events `image/received`, `image/read`, `image/refused`. A fake provider for offline tests. A region
below the confidence floor is **refused** and logged, never smoothed into fluent text.

**Scope.** In: protocol, stage, events, confidence floor, fake provider. Out: any real model, image
generation, video, layout reconstruction.

**Evidence.** EVA's cross-script identifier failure — a system "helpfully" completing what it could not
read; `docs/harness/yazhi-harness-yzh.md` §4.1 (retrieved material is untrusted input).

**Done.** `python -m eval.voice.run --cases image_ta --provider scripted` passes offline; a low-confidence
region produces `image/refused`, not text.

**Growth metric.** Refusal precision — the share of refusals that were genuinely unreadable.

---

## AM_02 — Tamil print reading: forms, notices, receipts

**Owner:** Arivu · **Depends:** AM_01 · **Size:** L

**Problem.** Tamil print OCR is genuinely weak: Grantha letters (ஜ ஷ ஸ ஹ), the āytam (ஃ), Tamil digits
(௦–௯), and dense government forms with boxed fields. A user's job is not "OCR"; it is "which box do I sign,
and what does this notice ask for".

**Outcome.** Field-level extraction for four case types: a government form, a scheme notice, a clinic
receipt, a textbook page with a table. Each field carries text, confidence, and its bounding region. Tamil
digits normalise to the pack's spoken forms so Adhan and Yazh can use them without a second parser.

**Scope.** In: four case types, field schema, digit/Grantha handling, one swappable OCR provider behind the
seam. Out: handwriting (AM_03), translation, any non-Tamil script in v1.

**Evidence.** `docs/tokenizer/TOKENIZER_BENCH.md` fertility work shows where Tamil text breaks naive
tooling; the Grantha/āytam inventory in `ARCHITECTURE_SWARAM_SLM.md` §1.

**Done.** `reports/amudh_print_ta.json` reports per-field accuracy on a frozen 40-document set, with the
document hashes.

**Growth metric.** Field accuracy on the frozen set, reported with the refusal rate beside it.

---

## AM_03 — Handwriting and degraded scans: confidence before fluency

**Owner:** Arivu · **Depends:** AM_01 · **Size:** L

**Problem.** Handwritten Tamil — a shop receipt, a school note, a filled form — is where a vision model's
fluency becomes dangerous. A plausible wrong digit on a form is worse than an empty field, because the user
will act on it.

**Outcome.** Per-character or per-word confidence calibrated on a labelled sample; a hard refusal floor; a
"needs a human" state that reaches the UI without shame. A named set of hard cases: cursive ழ, ள, ற
confusions, struck-through text, folded paper, phone-camera skew.

**Scope.** In: calibration, refusal floor, hard-case set, degraded-scan fixtures. Out: training our own
handwriting model, restoration/enhancement, forgery detection.

**Evidence.** EVA's letter/digit homophone class is the same failure at a different sense; the abstention
rule in Puram mode (`yazhi-modes-agam-puram.md` §1.2).

**Done.** A calibration report with reliability bins; a hard-case set where refusal is the expected outcome
and is asserted.

**Growth metric.** Calibration error (predicted vs observed accuracy) — the number that makes a confidence
trustworthy.

---

## AM_04 — Vision eval: field accuracy beside refusal rate

**Owner:** Arivu · **Depends:** AM_02 · **Size:** M

**Problem.** An OCR score without a refusal rate is a sales number. A system that reads 92% of fields and
guesses the rest is worse than one that reads 85% and refuses 15%.

**Outcome.** `eval/vision/` cases with expected fields and expected refusals, provenance per trial (image
digest, engine + version, seed, raw output before parsing), and a report that always prints accuracy and
refusal together, plus a confusion table for the Tamil letters that actually confuse.

**Scope.** In: cases, report schema, provenance, confusion table. Out: publishing a leaderboard, comparing
against vendors without running their code.

**Evidence.** EVA's pass^k lesson: consistency beats average. Same rule, different sense.

**Done.** `python -m eval.vision.run` offline green; the report fails if either accuracy or refusal is
missing.

**Growth metric.** Field accuracy at a fixed refusal rate — the only honest way to compare two readers.

---

## AM_05 — Document → structured handoff to Adhan

**Owner:** Thozhar · **Depends:** AM_02 · **Size:** M

**Problem.** Reading a document is half the job. The other half is carrying it into a decision — "this
notice gives you 30 days", "this form needs two documents you do not have" — without Adhan inventing what
Amudh could not read.

**Outcome.** A typed handoff: fields with confidence and region, a citation back to the image region, and an
explicit `unread` list that Adhan must treat as unknown. Puram rule enforced: a claim about the document
must cite a field; an `unread` field cannot be reasoned over, only asked about.

**Scope.** In: handoff schema, citation to region, `unread` propagation, one end-to-end case (notice →
answer with citations). Out: legal advice, form filling, any write-back to a government system.

**Evidence.** `yzh` Puram abstention rule; the citation discipline in `docs/harness/yazhi-modes-agam-puram.md`.

**Done.** An end-to-end case where the answer cites the field it used and the run abstains on the unread
one; the citation resolves to a region in the image.

**Growth metric.** Citation coverage — share of document-derived claims that point to a region.

---

## Sign-off

| Field | Value |
|---|---|
| Status | `proposed` — awaiting signature |
| Signer | _name_ |
| Signed on | _YYYY-MM-DD_ |
| Signs | five stories, waves 1–3, and the program exit above |
| Does not sign | training our own handwriting model, image generation, any write-back to a government system |
| Signature means | a fluent wrong field is a defect, not a quality trade-off |
