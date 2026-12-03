# Words decide weight

Status: current · Owner: Arivu · Verified: 2026-12-03

> **WORDS DECIDE WEIGHT.**
> What we name a thing decides what gets built, what gets measured, and what gets forgiven.

A story titled "improve voice quality" weighs nothing: no owner can finish it, no reviewer can fail it, and
it will be reopened every quarter. A story titled "identifier WER below 1% on Tamil letter/digit fixtures"
weighs a week of work and can be failed on a Tuesday. Same intent, different words, different outcome.

This file is the vocabulary. Every plan in `docs/strategy/` uses it; a plan that invents a synonym is
asking to be re-litigated.

---

## 1. ID spaces — one product, one prefix

| Space | Product | Sense | Plan |
|---|---|---|---|
| `AD_` | Adhan | text — reading and writing Tamil, and the harness worker that carries voice and vision | `AD_STORY_PLAN.md` |
| `YZ_` | Yazh | voice — hearing and speaking | `YZ_STORY_PLAN.md` |
| `AM_` | Amudh | vision — seeing Tamil paper, forms, images | `AM_STORY_PLAN.md` |
| `F0–F7` | — | foundations: contracts that must exist before training | `../voice/FOUNDATIONS.md` |
| `S0–S5` | — | stages of the voice build | `../voice/INDIC_VOICE_PLAN.md` |

Rules:

- **One prefix per product, no fourth space.** `AD-YZ` was withdrawn on 2026-12-03. Adhan owns the harness
  worker, so a capability that crosses text into voice or vision still belongs to the Adhan that serves it. A
  story that exists only because two products meet is an `AD_` story that names its dependency — not a new
  prefix. Four prefixes for three products is how a vocabulary starts lying about its own scope.
- **Underscore, not hyphen.** `AD_01`, never `AD-01`. The underscore keeps the number visibly attached to the
  product; `AD-01` reads as a subtraction in prose (`AD` minus `01`) and sorts wrong in a plain-text queue,
  where `AD-01` and `AD_1` and `AD-001` become three different stories.
- A story belongs to **one** prefix. If it needs two, it is an `AD_` story with a `Consumes:` line naming the
  `YZ_` or `AM_` stories it depends on.
- IDs are never reused and never renumbered after publication. A dead story keeps its number and says
  `withdrawn`, so a link from six months ago still resolves to an explanation.
- The number is not a priority. Waves are; see each plan's sequencing table.
- Every plan ends with a **sign-off block**. A plan is `proposed` until a human signs it; the signature is
  the date and the name, not a thumbs-up in chat.

## 2. Change, not PR

`*-change` is the unit of work: it lands as a pull request, a doc edit, or a config change. **Pull request**
names the GitHub mechanism, and only that. Skill `org-impactful-change` owns the contract.

| Say | Not | Because |
|---|---|---|
| change | PR | a doc fix has no PR and still needs evidence |
| story | ticket, task | a story has an outcome and a done condition; a task has neither |
| issue | bug | not every issue is a defect |

## 3. The words that carry weight

| Say | Not | Because |
|---|---|---|
| **worker** | model, LLM | in `yzh` the model is replaceable; the worker is the seam |
| **stage** | step, pipeline, chain | a stage has a contract, a budget and an event; a step has none |
| **gate** | filter, check, validator | a gate can refuse and spends nothing; a filter silently mutates |
| **seam** | interface, integration point | a seam is where a provider is swapped; an interface is where a type is declared |
| **pack** | config, registry | a pack is data for one language; a second registry is a fork |
| **abstention** | refusal, "I don't know" | abstention is a first-class correct answer, not a failure state |
| **eval** | benchmark | a benchmark is public and frozen; an eval is ours and changes weekly |
| **voice / text / vision** | TTS, ASR, OCR | at product level we name the sense, not the component |
| **Tamil-first SLM** | Tamil LLM | the claim is scope, not scale — and we can defend scope |

**Banned in a title or a pitch:** *seamless*, *AI-powered*, *smart*, *chatbot*, *revolutionary*, *AGI*,
*"India's own LLM"*, *voice cloning* (unless a release is on file — see `../voice/INDIC_VOICE_PLAN.md` §7).
Each one is a promise the first reviewer can falsify, and none of them names an owner.

## 4. Tamil first, loanword second

Where a Tamil word already carries the meaning, the plan uses it — not as decoration, but because the word
is the specification:

| Tamil | English | What it fixes |
|---|---|---|
| **அறம்** | ethics | the gate that runs before the expensive stages |
| **அகம் / புறம்** | inner / outer | the mode that decides register, evidence and voice |
| **கேள்** | listen | the stage that hears, not "the ASR step" |
| **ஒலி** | voice | the stage that speaks, not "the TTS call" |
| **காண்** | see | the stage that reads an image, not "the OCR hook" |
| **முப்பொருள் / முப்பால்** | the threefold | the reading frame and the decision check |

A Tamil term in a plan that has no code behind it is poetry. A Tamil term that names a stage, a field, or a
gate is a specification. Keep the second kind.

## 5. The naming tests

Before a story title is accepted, it must pass three:

1. **Falsifiable** — a reviewer can run something and say "no".
2. **One owner** — the title names a capability one role owns end to end.
3. **Survives Tamil** — the title can be said in Tamil without a loanword standing in for the outcome.

If it fails (1), it is a wish. If it fails (2), it is a committee. If it fails (3), the product is being
described in someone else's language, and the users will hear it.
