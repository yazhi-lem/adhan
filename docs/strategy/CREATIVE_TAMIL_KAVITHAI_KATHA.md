# Kavithai & katha — capability spec, mechanisms, data and eval

**2026-12-08.** New capability axis. Today `CAPABILITIES.md` explicitly says the Sangam
axis does **not** generate new classical poetry; this document changes that scope and
defines what "comfortably writes good kavithais and kathas" means, how to build it, and how
to know when it is true.

Companion: [`GAP_ANALYSIS_2026-12.md`](GAP_ANALYSIS_2026-12.md) §3–4 (the gap in numbers) ·
[`PURE_AND_FAST_E2E.md`](PURE_AND_FAST_E2E.md) (the production spine).

---

## 0. Two products, not one

| Product | What the user asks | Binding constraint | Realistic first ship |
|---|---|---|---|
| **Verse engine** (கவிதை) | "ஒரு கவிதை எழுது", "இதை வெண்பாவாக மாற்று", "குறிஞ்சி பற்றி 8 வரி" | **metre** — a finite-state constraint we can enforce | small model + prosody automaton + best-of-N |
| **Story engine** (கதை) | "ஒரு சிறுகதை எழுது", "இந்தக் கதையின் முடிவை மாற்று" | **coherence** — data + context + planning | 40M for simple katha, 300M for rich |

"Comfortably" is defined as: **≥90% of requests yield a usable draft in one go**, median
latency < 5 s on phone for an 8-line kavithai, and ≤1 retry for a 300-word katha. "Good" is
defined by the human rubric in §7, not by a benchmark alone.

---

## 1. The linguistic ground truth (what the model must respect)

### 1.1 யாப்பிலக்கணம் — the six prosodic elements

| Element | Tamil | What it is | Why the decoder needs it |
|---|---|---|---|
| Letter | எழுத்து | kuril / nedil / pulli | determines asai weight |
| Metreme | அசை | **நேரசை** (nedil, or kuril+pulli) · **நிரையசை** (kuril + mei) | the atomic rhythm unit |
| Foot | சீர் | 2–4 asai; 2-asai types: தேமா (ner+ner), புளிமா (nirai+ner), கூவிளம் (ner+nirai), கருவிளம் (nirai+nirai) | line is counted in seer |
| Linkage | தளை | rules joining adjacent seer (e.g. வெண்டளை) | a line can be metrically wrong even with correct seer |
| Line | அடி | குறளடி (2 seer) · சிந்தடி (3) · அளவடி (4) · நெடிலடி (5+) | line length is a hard target |
| Ornament | தொடை | மோனை (initial alliteration) · எதுகை (second-letter rhyme) · இயைபு (end assonance) · அந்தாதி (chain) | what makes it *sound* like a poem |

### 1.2 Metres we must support (in order)

| Metre | Structure | Priority |
|---|---|---|
| குறள் வெண்பா | 2 அடி × 7 சீர், fixed தளை | P0 — Thirukkural is the gold corpus |
| வெண்பா (4 அடி) | 4 lines, venba talai | P0 |
| ஆசிரியப்பா | 4+ அடி, alavadi/nediladi | P1 |
| கலிப்பா | 4+ அடி, taniseer + kattalai | P1 |
| வஞ்சிப்பா | 4+ அடி | P2 |
| விருத்தம் / தாழிசை / துறை | syllable-counted, 22 forms | P2 |
| புதுக்கவிதை (free verse) | no metre; line breaks, imagery, spoken register | P0 — the common modern ask |

**Do not confuse the two registers.** Modern "கவிதை" is usually *புதுக்கவிதை* (free verse):
no venba rules, but imagery, rhythm and lineation matter. The product must know which one
the user asked for, and the default for "கவிதை எழுது" is free verse.

### 1.3 Tiṇai — the conditioning we already have

`TINAI_CONDITIONING.md` and `model/tinai.py` give five landscapes with *karupporul*
(setting) and *uripporul* (feeling), plus 2,687 weak labels. That is a ready conditioning
signal for "குறிஞ்சி பற்றி ஒரு கவிதை" and for imagery consistency in katha. Today the
mechanism exists but no trained model uses it; this plan gives it a product use.

---

## 2. Capability ladder (measurable exits)

| Level | Capability | Prompt example | Exit criterion |
|---|---|---|---|
| **L0** | Complete a line in metre | "இந்தக் குறளின் இரண்டாம் அடியை நிறைவு செய்: …" | ≥90% metre-valid completions (constrained) |
| **L1** | Free-verse kavithai on a theme | "மழை பற்றி 8 வரி கவிதை" | human ≥3.2/5; ≥80% theme adherence |
| **L2** | Metrical verse in a named metre | "குறிஞ்சி பற்றி ஒரு வெண்பா" | ≥95% valid in requested metre (constrained); ≥70% unconstrained |
| **L3** | Simple katha (5–8 sentences) | "ஒரு சிறுவன் தன் நாயைத் தொலைத்த கதை" | ≥85% arc-complete; 0 character contradictions |
| **L4** | Rich katha (500–1,000 words) | "புதுமைப்பித்தன் பாணியில் ஒரு சிறுகதை" | human ≥3.5/5; ≥90% arc; tense/person consistent |
| **L5** | Revise to a constraint | "இதை வெண்பாவாக மாற்று", "முடிவை சோகமாக்கு" | ≥80% of edits satisfy the constraint; meaning preserved ≥3.5/5 |

**L0–L2 are shippable at 15–40M params. L3 at 40M with a synthetic simple-story corpus. L4
needs 100–300M. L5 needs L2+L3 plus revision SFT.** Do not promise L4 on an L2 timeline.

---

## 3. The three mechanisms

### 3.1 Prosody kernel — deterministic, no model

Port/vendor **`codetiger/tamil-yaappu-analyzer` (Apache-2.0)** or reimplement its pipeline:

```
text → graphemes → syllables → asai (ner/nirai) → seer (vaaippaadu, seer_group)
     → talai (junction) → adi (line) → toai (etukai/monai/iyaipu) → metre + is_valid
```

It already classifies venba (kural, sindhiyal, nerisai, innisai, pahrodai), asiriyappa,
kalippa and vanjippa, and is validated on 1,574+ verses including all 1,330 Thirukurals. Use
**Avalokitam** (AGPL-3.0) only as an external oracle in evaluation — never vendor AGPL code
into MIT Adhan. `thepulimaangani` has no licence file: do not copy.

Deliverables: `src/adhan_slm/creative/prosody.py` (pure Python, no JAX), a 200-verse gold
set with expected analyses, and a CLI `adhan prosody`.

### 3.2 Constrained decoding — metre as a finite-state mask

The alphabet makes this tractable: the decoder emits **aksharas**, and asai weight is a
function of the akshara. A `ProsodyState` tracks
`(asai_count, seer_sequence, line_index, talai_class, syllable_position)`; for each target
metre the set of valid continuations is precomputed.

Two modes, with an explicit trade-off:

| Mode | How | Metre validity | Speed |
|---|---|---|---|
| **Hard mask** | decode one akshara at a time; mask any akshara that breaks the automaton | ≥95% | ~1× baseline decode (more steps) |
| **Block + verify** | decode Fusion blocks (1–8 aksharas), reject a block if any prefix is invalid; backtrack on failure | ≥85% | ~1.5–2× (rejections) |
| **Soft bias** | add logit bias toward the required asai class; no hard mask | ~50–70% | 1× |

Use **hard mask for named metres**, **soft bias for free verse**. This is the same idea as
GBNF grammar-constrained decoding in llama.cpp, specialised to Tamil prosody — and because
it operates on a 417-row closed alphabet, the mask is a small lookup table, not a parser.

### 3.3 Verifier + best-of-N — make a small model look deliberate

At inference: sample N=8 (verse) or N=4 (katha), score each with

```
score = w1·prosody_valid + w2·(1 − repetition) + w3·tamil_purity
      + w4·theme_similarity + w5·imagery_density − w6·plagiarism_risk
```

and return the best, plus one alternate. Prefix caching makes the N samples share the
prompt prefill, so the cost is ~N× decode, not N× prefill. This is the cheapest quality
lever available to a small model and it is fully deterministic to audit.

---

## 4. Data plan (licence-checked)

| Source | What | Licence | Use | Verdict |
|---|---|---|---|---|
| **Thirukkural** (1,330) | 2-line venba gold | public domain | metre gold set + SFT | ✅ ingest |
| **Sangam** (674 verses + 1,847 urai) | classical verse + commentary | Yazhi/open-sangam | pretrain + tiṇai conditioning | ✅ already have |
| **Project Madurai** | Akananuru, Purananuru, Kalithokai, Pattuppattu, Ettuthokai | PD text; check transcription terms | classical metres | ✅ after terms check |
| **`abishekmahi/tamil-kavithai`** | modern kavithai | **MIT** | free-verse style | ✅ |
| **`Chandrasekar/thirukkural-yaappu`** | prosody-annotated Kural | **CC-BY-SA-4.0** | *reference only* — share-alike | ⚠️ generate our own annotations instead |
| **`Naveen934/tamil_data_puthumaippittan_short_stories`** | Pudhumaipithan short stories | **MIT** + author PD (d. 1948) | modern katha style | ✅ |
| **`Naveen934/tamil_data_sujatha_story`** | Sujatha stories | Sujatha d. 2008 → in copyright | — | ❌ do not use |
| **`dearprakash/tamil_novels`** | novels | no licence | — | ❌ do not use |
| **`TamilThagaval/thirukkural-dataset`** | Kural | no licence | — | ❌ use PD text directly |
| **Tamil Wikipedia** | prose | CC-BY-SA-4.0 | general prose, with attribution manifest | ⚠️ attribution required |
| **Synthetic "Chinna Katha"** | 50k simple stories | generated by us (teacher terms recorded) | L3 simple katha | ✅ build |
| **Teacher-generated kavithai** | SFT pairs | teacher licence recorded | SFT | ✅ with disclosure |

**Annotation pipeline:** run the Apache-2.0 prosody kernel over every verse to produce
`asai_seq`, `seer_seq`, `talai`, `metre`, `is_valid` as *sidecar* fields. Never train on the
CC-BY-SA annotation file when our own tool can reproduce it.

**Chinna Katha (Tamil TinyStories):** 3 tiers — 3–5 sentences, 5 scenes, 300–500 words —
built from a controlled vocabulary and a fixed arc schema (character → want → obstacle →
turn → resolution). TinyStories showed 2.5M–33M-param models write coherent short stories
on such a corpus; this is the cheapest path to L3.

**Volume targets:** ≥2M aksharas classical verse, ≥3M modern kavithai, ≥5M katha prose,
≥5M synthetic simple katha, plus ≥200k verified instruction pairs. Anything less and the
capability is a demo.

---

## 5. Training plan

| Stage | Data | Objective | Gate |
|---|---|---|---|
| **C-1 continued pretrain** | creative slice 15–20% poetry, 10–15% story, mixed at the decay phase | next akshara | bits/akshara on held-out creative slice does not regress; creative slice perplexity falls |
| **C-2 SFT** | instruction → (plan → text) for kavithai and katha | assistant-turn loss | L1/L3 exits |
| **C-3 verifier-DPO** | chosen = metre-valid + human ≥4; rejected = invalid/generic | DPO | ≥5 pp human win over SFT, metre validity up |
| **C-4 best-of-N** | no training | verifier ranking | ≥90% usable in one shot |
| **C-5 revision SFT** | edit instructions | assistant-turn loss | L5 exit |

**Plan-then-write is mandatory for katha.** A 40M model cannot hold a 1,000-word arc in one
pass; it can fill a scene card. Train both stages and run them at inference:

```
prompt → logline + character sheet + 5 scene cards → prose per card → consistency check
```

For kavithai, the plan is explicit: `theme, tiṇai, metre, imagery set, rhyme scheme` →
verse. Train the plan field so the model learns to commit before it writes.

**DPO is allowed here for the first time** because the prosody kernel is a *deterministic
verifier* — the RUNWAY rule ("DPO only with a verifier") is satisfied without a human
preference set for every pair.

---

## 6. Story-specific architecture (katha)

| Problem | Mechanism |
|---|---|
| Arc collapses | fixed 5-beat schema in the prompt; score arc completeness |
| Character drift | character sheet in the prefix; name/pronoun tracker after generation |
| Tense/person drift | regex/parser check on verb endings; regenerate the offending scene |
| Repetition | 4-gram repetition penalty + distinct-n scoring in best-of-N |
| Weak endings | require a "turn" card before the resolution; score closure with a classifier/human |
| Context limit | 2,048 blocks (≈4,100 aksharas ≈ 1,000 words); scene-by-scene generation with a compressed story bible |
| Anachronism (classical) | banned-object list (phone, car, current politics) for Sangam settings |

The consistency checker is the story analogue of the prosody kernel: deterministic,
cheap, and able to reject a draft before the user sees it.

---

## 7. Evaluation

### 7.1 Automatic

| Metric | Applies | Target |
|---|---|---|
| **Metre validity** (kernel `is_valid`) | L0, L2 | ≥95% constrained, ≥70% unconstrained |
| **Requested-metre match** | L2 | ≥90% |
| **Talai validity** | L2 | ≥90% |
| **Toai coverage** (etukai/monai) | L1, L2 | ≥60% of verses with ≥1 ornament |
| **Theme adherence** (embedding similarity to prompt) | L1, L4 | ≥0.55 cosine (calibrated) |
| **Imagery density** (karupporul nouns / 100 aksharas) | L1, L2 | ≥ corpus median |
| **Distinct-2 / distinct-3** | L1–L4 | ≥ 0.8× human corpus |
| **Arc completeness** (5-beat classifier + human spot check) | L3, L4 | ≥85% |
| **Character consistency** | L3, L4 | 0 contradictions / story |
| **Tense/person consistency** | L3, L4 | ≥95% sentences |
| **Length adherence** | all | ≥90% within ±15% |
| **Plagiarism** (8-gram overlap, longest common substring) | all | ≤5% of outputs with >20% overlap |
| **Tamil purity** | all | ≥95% Tamil-script aksharas on Tamil turns |

### 7.2 Human rubric (primary for "good")

3 native reviewers, 100 prompts per level, 1–5 scale:

| Axis | What reviewers judge |
|---|---|
| Imagery | fresh, concrete, sensory — not generic |
| Emotion / tiṇai fit | does it land the feeling the prompt asked for? |
| Language | grammar, sandhi, natural word order, register consistency |
| Originality | not a paraphrase of a known verse; no memorised Kural |
| Overall | would you publish/share it? |

Report mean ± CI and Krippendorff's α (target ≥0.6). A model that wins automatic metrics but
loses the human rubric is not shipped.

### 7.3 Anti-gaming

- Keep the 200-verse gold set and 100 human prompts **sealed** until a checkpoint is frozen.
- Report unconstrained and constrained results separately; constrained validity is not
  evidence of model quality.
- Report "generic-but-valid" verses as failures in the human rubric, even when metre passes.

---

## 8. Pure & fast budgets for creative mode

| Budget | Target |
|---|---|
| Purity | licence-clean corpus; no verbatim copyrighted text; synthetic data disclosed; no living-poet style claims |
| Tamil purity | ≥95% on Tamil turns; 0 English leakage in verse |
| Prosody check | <1 ms per verse (pure Python, no JAX) |
| Kavithai latency | 8-line free verse <5 s phone; metrical (constrained + best-of-8) <10 s |
| Katha latency | 300-word katha <60 s phone (scene-by-scene), streaming per scene |
| Memory | creative mode must fit the same ≤30 MB INT4 artifact as chat |
| Speed rule | best-of-N shares the prefix KV; N=8 costs ~N× decode, not N× prefill |

---

## 9. Milestones & kill criteria

| ID | Milestone | Exit | Size |
|---|---|---|---|
| C-1 | Spec + sealed gold set (200 verses, 100 kavithai prompts, 50 katha prompts) | committed, hashes sealed | 1 wk |
| C-2 | Licence-checked ingest + prosody sidecars | datasheet with per-source licence + counts | 2 wk |
| C-3 | Chinna Katha corpus (50k stories, 3 tiers) | ≥5M aksharas, arc schema validated | 2 wk |
| C-4 | Prosody kernel + hard-mask decoder | 95% validity on 200-verse completion set | 2 wk |
| C-5 | SFT (kavithai + katha, plan→text) | L1 and L3 exits | 2 wk + GPU |
| C-6 | Story pipeline (scene cards + consistency checker) | 0 character contradictions on 50 stories | 2 wk |
| C-7 | Verifier-DPO + best-of-N | +5 pp human win; 90% one-shot usable | 2 wk |
| C-8 | Human evaluation panel | α ≥0.6; report published | 1 wk |
| C-9 | Anti-plagiarism + licence gate | CI fails on >20% 8-gram overlap | 1 wk |
| C-10 | Scale decision (40M vs 300M) | L4 go/no-go with cost | 1 wk |

**Kill criteria**

- Constrained metre validity <90% at 40M → the automaton is wrong, not the model; fix C-4.
- Unconstrained metre validity <40% at 40M → ship as a **verse assistant** (completion, L0–L1), not a poet.
- Human overall <3.0/5 after SFT + best-of-8 → the data/teacher is the problem; do not scale.
- >5% of outputs with >20% 8-gram overlap → stop, fix data/memorisation before any release.
- Arc completeness <80% at 40M → ship "story outline + scene cards", not full prose.
- Katha needs >300M for L3 → drop L3 from the 2027 scope and keep L0–L2.

---

## 10. Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| **Copyright** | lyrics/novels are the obvious training data and the fastest lawsuit | licence table above; 8-gram audit; exclude no-licence datasets |
| **Style imitation of living poets** | "புதுமைப்பித்தன் பாணி" is fine (PD); a living poet is not | allow PD/style labels, refuse named living persons |
| **Metric gaming** | valid-but-generic verse passes metre checks | human rubric is primary; "generic" counts as failure |
| **Metre mask kills creativity** | hard constraints can make output dull | hard mask for named metres, soft bias for free verse; best-of-N reranking |
| **Small-model katha is shallow** | 40M cannot do rich prose | ship L3 simple katha; L4 only at 300M |
| **Anachronism** | Sangam setting with modern objects | banned-object list + reviewer check |
| **Teacher data leakage** | teacher outputs may reproduce copyrighted text | provenance per row; leak filter against copyrighted corpora |
| **Overclaim** | "writes like a poet" is a human judgement | publish rubric, α, and the failures |

---

## 11. What changes in the plan

- **New capability axis** in `CAPABILITIES.md`: *Creative (kavithai, katha)*, with L0–L5 and
  the ship bars above. Remove the line that says poetry generation is out of scope.
- **New factory rows** C-1…C-10, mapped after PF-1…PF-14. C-4 (prosody kernel) can start
  **this week on CPU** and is independent of the Fusion smoke.
- **New eval family** in `bench/tamil-bench`: `kavithai_metre`, `kavithai_human`,
  `katha_arc`, `katha_human`, `plagiarism`.
- **New data row** in `DATA_WEIGHTING.md`: creative slice 15–20% poetry / 10–15% story at the
  decay phase, subject to the licence table.
- **No new tokenizer.** The closed alphabet is what makes the metre mask cheap; a BPE would
  break it.

---

## 12. Sources

| Claim | Source |
|---|---|
| Prosody elements and 22 metres | `virtualvinodh/avalokitam` README (AGPL-3.0; oracle only) |
| Metre classifier validated on 1,574+ verses incl 1,330 Kurals | `codetiger/tamil-yaappu-analyzer` README (Apache-2.0) |
| Modern kavithai dataset, MIT | `abishekmahi/tamil-kavithai` (HF) |
| Pudhumaipithan stories, MIT + PD author | `Naveen934/tamil_data_puthumaippittan_short_stories` (HF) |
| Prosody-annotated Kural, CC-BY-SA-4.0 | `Chandrasekar/thirukkural-yaappu` (HF) |
| Small models write coherent simple stories | Eldan & Li, *TinyStories*, arXiv:2305.07759 |
| Tiṇai conditioning mechanism | `docs/architecture/TINAI_CONDITIONING.md`, `model/tinai.py` |
| 2,687 labels, 674 verses + 1,847 urai | `docs/corpus/SANGAM_INGEST.md` |
| Creative capability currently excluded | `docs/behaviour/CAPABILITIES.md` |
