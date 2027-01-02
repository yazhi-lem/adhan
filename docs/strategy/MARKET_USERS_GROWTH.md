# Market, users, and model growth — Adhan / Yazh / Amudh

Status: proposal — awaiting signature · Owner: Kanaku (market) + Arivu (growth loop) · Verified: 2026-12-03
Stories: [`AD_STORY_PLAN.md`](AD_STORY_PLAN.md) · Voice: [`../voice/INDIC_VOICE_PLAN.md`](../voice/INDIC_VOICE_PLAN.md)

**The product split.** Three models, three senses, one harness:

| | Product | Sense | Ships as |
|---|---|---|---|
| **Adhan** | text | reading and writing Tamil | `HARNESS_WORKER=adhan` behind `yzh` |
| **Yazh** | voice | hearing and speaking | `கேள்` / `ஒலி` stages (`SpeechIn`/`SpeechOut`) |
| **Amudh** | vision | seeing Tamil — scans, forms, handwriting, images | an `ImageIn` provider, same seam discipline |

Every number below is either measured in this repo or marked **hypothesis**. Nothing is quoted to a
customer until Kanaku has a source in the row.

**Program exit:** one sourced row per claim, twenty interviews with the *workaround* as the question, and a
weekly growth report that a reviewer can re-run.

---

## 1. What we can say with evidence (and nothing more)

| Claim | Evidence in this repo | Honest limit |
|---|---|---|
| Tamil is expensive in English-centric tokenizers | **4.21×** tokens on the same text (`docs/tokenizer/TOKEN_TAX_BENCHMARK_V3.md`) | compression is not reasoning |
| Our tokenizer is 3–4× cheaper per akshara | 0.30–0.37 tok/akshara, 100% lossless (`MULTILINGUAL_SCOPE.md` §1) | fertility ≠ quality |
| We have a real corpus, not a demo | 293M Tamil tokens, 1.33M docs, dedup + PII stats per datasheet | 293M is a rounding error to a frontier lab |
| Edge-size is ours | 8M-param nano runs on CPU | small models lose on reasoning, and we say so |
| Voice agents fail Indian languages on *experience* | EVA-Multilingual: Hindi EVA-X **−18** pts vs English, German −6 | one trial for localized runs; synthetic callers |
| No Dravidian language in the only multilingual voice benchmark | EVA covers 9 languages, none of them ta/te/kn/ml | an absence is not a win until we publish a number |

**Positioning that follows from the evidence, not from ambition:**

> Adhan is the Tamil model that costs a third of the tokens, runs on the box you already own, and
> refuses to guess. Yazh gives it a voice. Amudh lets it read the paper in your hand.

**Positioning we will not use:** "beats GPT on Tamil", "India's own LLM", "AGI for Tamil". All three are
claims we cannot defend in a review, and the first reviewer who asks for a benchmark will end the meeting.

---

## 2. Market analysis

### 2.1 Structure

Three kinds of competitor, and we lose to each on a different axis — so the pitch differs by segment:

| Class | Examples | Beats us on | We beat them on |
|---|---|---|---|
| Frontier multilingual | Gemini, GPT, Claude | reasoning, long context, tools | cost per Tamil token, offline, data residency, refusal behaviour |
| Indic-first labs | Sarvam, Krutrim, AI4Bharat releases | funding, benchmark coverage, ASR/TTS polish | edge footprint, licence (MIT/Apache), tokenizer efficiency, one-time pricing |
| Government / public infra | Bhashini, Digital India stacks | procurement access, dataset scale | speed, openness, no vendor lock, Tamil-register quality |

Nobody is selling **an 8M-parameter, MIT-licensed, Tamil-native model that runs offline with a voice loop**.
That is a small, defensible, unglamorous market. It is also the one our hardware can serve.

### 2.2 Segments, ranked by fit (not by size)

| # | Segment | Job to be done | Why us | Why not us | Fit |
|---|---|---|---|---|---|
| 1 | **Tamil-medium education** (govt + aided schools, classes 6–12) | explain a lesson, a sum, a poem in Tamil, offline, on a shared laptop | no data cost, no internet, Tamil register, teacher-reviewable | device quality varies; content licensing | **high** |
| 2 | **Civic / e-sevai assistance** (Tamil Nadu, co-operatives, NGOs) | "which form, which document, which office" in Tamil | sovereignty is a procurement requirement, not a nice-to-have | procurement cycles are long; liability | **high** |
| 3 | **Accessibility** (visually impaired, low-literacy adults) | read aloud, dictate, explain a document | voice + text + offline in one stack | TTS quality bar is high; we are not there yet | **high, later** |
| 4 | **Healthcare front desk** (clinics, small hospitals) | Tamil patient intake, explain a prescription | DPDP pressure pushes local processing | clinical risk: needs Puram abstention, not fluency | **medium** |
| 5 | **SMB / retail voice** (kirana, pharmacy, workshop) | take an order, log it, in spoken Tamil | Yazh voice on a local box, no per-minute API | noisy audio, code-switch, hardware support | **medium** |
| 6 | **Legal aid / citizen rights** | read a Tamil notice, explain the options | Tamil document fidelity, citations | trust and liability; needs lawyer review | **medium** |
| 7 | **Media / creators** | transcribe, subtitle, OCR Tamil scans (Amudh) | Tamil-first OCR is genuinely bad elsewhere | commodity tools are free | **low–medium** |
| 8 | **Diaspora** (SG, MY, UK, CA, US) | Tamil that doesn't drift into English | willing to pay, high code-switch tolerance | they already pay for frontier tools | **low, until voice is good** |

### 2.3 Business-model hypotheses (Kanaku to validate)

| Hypothesis | Shape | Test | Kill if |
|---|---|---|---|
| H1 — OSS model, paid vault | MIT weights + Agam enterprise appliance (support, compliance, air-gap) | 10 paid pilots in segment 2 | <2 pilots in 90 days |
| H2 — one-time device licence | per-device, perpetual, no subscription (org principle) | pricing probe at ₹X across 3 segments | WTP below support cost |
| H3 — solidarity pricing | schools/NGOs at cost, commercial funds it | 5 NGO deployments | support load exceeds 1 day/month |
| H4 — services-first | Tamil corpus + eval + fine-tune as a service | 3 paid engagements | margin below 30% |

The org principle "one-time > subscription" is a constraint, not a preference: it rules out per-token
API pricing as the primary model, which is also why **cost per token is our story and not our invoice**.

### 2.4 Market risks

- **Frontier drift.** Gemini/GPT improve on Tamil for free. Mitigation: offline, sovereignty, price — none
  of which a better API fixes.
- **Benchmark capture.** A competitor publishes Tamil numbers first and defines the frame. Mitigation:
  publish ours with provenance and pass^k, and be the ones who added Tamil to EVA.
- **"Good enough" translation.** Google Translate is free and familiar. Mitigation: never sell translation;
  sell explanation, refusal, and offline.
- **One procurement loss = a quarter.** Mitigation: keep OSS distribution as the parallel channel.

---

## 3. User analysis

Five personas. Each one has a workaround today; the workaround is the real competitor.

| Persona | Today's workaround | What breaks | What they'd switch for |
|---|---|---|---|
| **Selvi, 34 — Tamil-medium science teacher, govt school** | WhatsApp group + Google Translate + a senior teacher's notes | English answer to a Tamil question; no internet in the lab; can't trust it in front of a class | Tamil explanation she can read aloud, offline, that says "I don't know" |
| **Muthu, 52 — e-sevai operator, taluk office** | printed checklists, trial and error at the counter | wrong form → citizen sent home; no audit trail | a Tamil answer with the source, and a refusal when the source is missing |
| **Anitha, 41 — clinic front desk** | paper register + a relative who speaks English | patient can't describe symptoms; staff can't explain dosage | Tamil intake, printed in Tamil, no cloud |
| **Karthik, 29 — kirana owner** | phone calls, a notebook, a nephew | orders lost in transcription; code-switch is normal, tools treat it as an error | voice in, Tamil order out, on the shop's own machine |
| **Ravi, 23 — blind student, Chennai** | screen reader reading English transliterations of Tamil | transliteration is unreadable; battery + data cost | Tamil text-to-speech that respects aksharas |

**Design consequences** (these become acceptance criteria, not vibes):

1. **Abstention is a feature.** "I don't have a source" must be a first-class output, not a failure state.
   Puram mode already encodes this; the UI must show it without shame.
2. **Register is per-surface.** A teacher gets formal Tamil; a shopkeeper gets conversational; `நீ` only
   where the bond warrants it. This is `pack.json` + mode, not a prompt hope.
3. **Offline is the product.** Any feature that requires a network is a different product.
4. **Voice must survive code-switch.** "இந்த order-அ confirm பண்ணு" is correct Tamil, not an error.
5. **Never log what we don't need.** `HARNESS_LOG_CONTENT=false` by default is a market asset in
   government and health; say so in the pitch.

---

## 4. Model growth — the loop, not the roadmap

"Model Growth" here means one measurable loop, run weekly, not a wish list of future training runs.

```
capture (consented)  →  label (native review + judge w/ provenance)  →  eval (per language, pass^k)
      ↑                                                                          ↓
      └────────────  ship (packs, prompts, nano weights)  ←── train (SFT / adapter) ──┘
```

**Stage contracts**

| Stage | Artifact | Rule |
|---|---|---|
| Capture | `data/growth/<week>.jsonl` | consented runs only; content off by default; digest, not bytes, for audio |
| Label | reviewed cases in `eval/voice/cases_ta.json` + `eval/` text cases | native speaker signs off; judge prompt hash recorded |
| Eval | `reports/growth/<week>.json` | per language, ≥3 trials, pass^k alongside pass@1 |
| Train | SFT / adapter checkpoint + datasheet | datasheet carries corpus, consent refs, fertility, code sha |
| Ship | pack edits, prompt edits, weights | every ship names the eval row that justified it |

**Growth metrics (weekly, one page)**

| Metric | Why it is the metric | Target shape |
|---|---|---|
| **Accepted-token yield** | how much of a real answer a Tamil user keeps | rising |
| **Identifier fidelity** | letters/digits/codes correct — EVA's actual failure | ≥99% on fixtures |
| **Abstention precision** | refuses when unsourced, answers when sourced | both directions measured |
| **pass^k per language** | consistency, the honest bar (EVA best: 7%) | rising, never reported alone |
| **bits per akshara** | quality normalised across tokenizers | falling vs the unigram floor |
| **Cost per voice turn** | ASR + stages + TTS in ₹ and ms | flat or falling as quality rises |
| **Consent coverage** | share of training clips with a register row | **100%, or nothing trains** |

**Anti-goals.** No training on unconsented audio. No publishing a number from a single trial. No
self-judging in a published score (`ARAM_HARNESS.md` runs Adhan-mini judging Adhan-nano — that is a smoke
test). No growth that trades abstention for fluency; a model that answers everything is a model we cannot
put in a clinic.

---

## 5. What we need before quoting any of this

1. Kanaku: one sourced row per claim in §1's table, or the claim moves to "hypothesis".
2. Arivu: the Swaram token measurement that replaces the provisional ~2.5× Tamil token estimate in
   `pack.json` — a wrong number is paid silently in latency.
3. Kaaval: F0 consent ledger green before the first in-house recording.
4. Maintainers: upstream-vs-fork decided for the Tamil EVA extension before the first published number.
5. Twenty interviews across segments 1, 2, 4 — with the *workaround* as the question, not the product.

---

## Sign-off

| Field | Value |
|---|---|
| Status | `proposal` — awaiting signature |
| Signer | _name_ |
| Signed on | _YYYY-MM-DD_ |
| Signs | the segment ranking, the four business-model hypotheses, and the growth loop's stage contracts |
| Does not sign | pricing, headcount, or any claim still marked hypothesis |
| Signature means | we sell abstention and cost per token, not fluency |
