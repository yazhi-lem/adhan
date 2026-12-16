# Gap analysis — from today's tree to "pure, fast, multilingual, and good at kavithai/katha"

**2026-12-08.** Gap analysis against four targets, in one register:

1. **Production E2E** — [`PURE_AND_FAST_E2E.md`](PURE_AND_FAST_E2E.md).
2. **Multilingual** — [`MULTILINGUAL_SCOPE.md`](MULTILINGUAL_SCOPE.md) (Tamil-first, 4 Dravidian scripts).
3. **Creative** — [`CREATIVE_TAMIL_KAVITHAI_KATHA.md`](CREATIVE_TAMIL_KAVITHAI_KATHA.md) (new capability).
4. **Purity & speed** — the P1–P6 / F1–F6 gates in the E2E plan.

A gap is only listed if it has **evidence in this repo** or **a measured number** behind it.
Severity: **S1** blocks a release or the capability, **S2** blocks quality, **S3** blocks
polish/credibility, **S4** docs hygiene.

---

## 1. Scorecard

| Dimension | State | One-line verdict |
|---|---|---|
| Ownership / purity | 🟡 | Fusion is ours by design; no product checkpoint exists yet, and boundaries still come from a BPE artifact |
| Language correctness | 🟢 | 0.0% akshara split, 0 unk, 10-script registry; this is the strongest asset |
| Data hygiene | 🟡 | MinHash + leak filter exist, are unwired, and no run has published counts (K11) |
| Licence cleanliness | 🟡 | Manifests exist; IndicCorp v2 has no declared licence; GPL corpora avoided by discipline, not by CI |
| Model capability | 🔴 | 14.5M research model at 1.820 bits/akshara; no Fusion smoke result; 0 chat/SFT product |
| Long-form / creative | 🔴 | No poetry or story capability, no prosody in the loop, no creative eval, 256-block context |
| Multilingual | 🔴 | Mechanism and cognate table exist; no shards, no ablation, no run |
| Artifact / edge | 🔴 | fp32 JAX only; GGUF weight-copy unimplemented; no INT8/INT4/ternary; no parity test |
| Serving | 🔴 | Single-request thread, p50 1,757 ms CPU, no KV cache/batching/streaming |
| Evaluation | 🟡 | Good bespoke probes + MILU/IndicQA/XNLI; no grammar, translation, creative, or sealed-set eval |
| Safety | 🔴 | Aram 0.13 with 7 CRITICAL at Stage 1b; untested on any product model |
| Plan/documentation | 🟡 | Strategy is sharp; factory has contradictions and stale dates |

---

## 2. Gap register

### 2.1 Blocking gaps (S1)

| ID | Gap | Evidence (current) | Required | Root cause | Fix | Cost |
|---|---|---|---|---|---|---|
| **G1** | No Fusion result | `fusion_lm.py`, `train_fusion.py`, `build_fusion_shards.py` **uncommitted**; only a 400K-char test shard; no 15M smoke report | E0/E1 bits/akshara vs 1.820 + block-head learned/not | prototype not run yet | PF-1 | 2–3 d CPU |
| **G2** | No product checkpoint | `checkpoints/` are research `adhan-nano`; no Fusion checkpoint | a 15M–40M checkpoint that beats Stage 1b on bits/akshara | G1 | PF-1 → PF-8 | 2–6 wk |
| **G3** | Context too short for katha | Fusion `max_blocks=256` ≈ 517 aksharas ≈ 100–130 words; nano 512 tokens ≈ 1,600 aksharas | ≥2,048 blocks (≈4,100 aksharas ≈ 1,000 words) | block context chosen for smoke | PF-5, creative C-3 | 3 d |
| **G4** | Creative corpus too small | Sangam 674 verses + 1,847 urai ≈ 482k tokens; Thirukkural ~100k aksharas; modern kavithai/story not ingested | ≥5–10M aksharas of licence-clean poetry + story, plus a synthetic simple-story corpus | corpus was built for QA/Sangam | C-2, C-3 | 2–4 wk |
| **G5** | No prosody kernel in the decode loop | no `yappu`/`asai`/`seer` code; `CAPABILITIES.md` explicitly excludes "generating new classical poetry" | deterministic eluttu→asai→seer→talai→adi→toai analyzer + finite-state decoder mask | out of scope until now | C-4 (vendor Apache-2.0 `tamil-yaappu-analyzer`) | 1–2 wk |
| **G6** | No creative evaluation | eval = Thirukkural/sandhi/morphology/kid prompts; no metre validity, imagery, arc, or human rubric | automated + 3-reviewer rubric with α ≥0.6 | capability did not exist | C-8 | 1–2 wk |
| **G7** | No story-coherence mechanism | no plan/scene/consistency code; 256-block context | outline→scene cards→prose, character sheet, tense/person checker | not attempted | C-6 | 2–3 wk |
| **G8** | No quantised artifact | fp32 JAX; `export_gguf.py` weight-copy not implemented; no INT4 | INT8 + INT4 + parity table, eval at shipped quant | export deferred | PF-11/12 | 1 wk |
| **G9** | Serving cannot meet a latency SLO | FastAPI thread, `generate_text` full recompute, no batching/streaming; p50 1,757 ms CPU | KV cache + streaming + continuous batching + prefix cache; p50 <300 ms CPU | server built for a demo | PF-9/10 | 2 wk |
| **G10** | Packing mixes documents | plain shards continuous-pack with **no document mask**; Fusion shards use EOS blocks | document-masked packing on every path | correctness shortcut | PF-5 | 1 d |
| **G11** | Purity is asserted, not enforced | no CI check; 148 reserved codepoints already shipped once in `tamil_slm/vocab.json` | `adhan purity check` fails CI on split/unk/licence/counts | discipline not automated | PF-4 | 0.5 d |
| **G12** | Safety gate fails | Aram 0.13, 7 CRITICAL (Stage 1b) | 0 CRITICAL, score >0.90 before release | no refusal SFT/safety data | C-7 + PF-17 | 2 wk |
| **G13** | Creative copyright controls absent | no n-gram audit, no lyric/novel exclusion policy | anti-plagiarism check (8-gram), licence filter, no living-poet style claims | not considered | C-9 | 1 wk |
| **G14** | No human evaluation panel | no native-reviewer protocol for creative quality | 3 reviewers, 100 prompts, rubric, α reported | no capability to judge | C-8 | 1 wk |

### 2.2 Quality gaps (S2)

| ID | Gap | Evidence | Required | Fix |
|---|---|---|---|---|
| G15 | Model capacity for long-form | best research model 14.5M; stories need ~100M+ (TinyStories shows simple stories at 2.5–33M, richer prose needs more) | 40M for simple katha, 300M for rich katha | C-10, tier plan |
| G16 | No register control | classical vs modern vs spoken not selectable | a register token/conditioner, tested | C-5 |
| G17 | No revision capability | no instruction→edit data | "make this a venba / shorten / change ending" SFT | C-5 |
| G18 | Multilingual unproven | no Telugu shards, no shared-slot ablation | 1 language + Tamil non-regression gate | PF-20 |
| G19 | Cross-script moat untested | IndicBERT-SS script-conversion baseline not run | ablation vs script conversion | PF-20 |
| G20 | Eval suite partial | no IndicXTREME/MultiBLiMP/FLORES-IN22/IndicIFEval | one report, all suites | PF-17 |
| G21 | No sealed set / judge protocol | no sealed prompts, no pairwise CI | Agaram-style sealed set | PF-18 |
| G22 | No verifier-DPO loop | DPO deferred; prosody gives a deterministic verifier | chosen=valid vs rejected=invalid pairs | C-7 |
| G23 | IndicCorp v2 licence unresolved | HF card declares no licence tag; source is 41–72% of corpus | licence decision or quarantine | R12 |
| G24 | No retrieval/motif bank | Sangam labels exist but no motif index | karupporul/uripporul motif retrieval | C-6 |
| G25 | No measured aksharas/s or TTFT | only end-to-end `/generate` p50/p95 | F4/F5 budgets in CI | PF-6 |

### 2.3 Credibility gaps (S3)

| ID | Gap | Fix |
|---|---|---|
| G26 | Tokenizer not independently installable | PF-13 package + HF card |
| G27 | Tokenizer speed Python 473.7 kchar/s | Rust default path, ≥10M chars/s |
| G28 | No model card "known failures" section | PF-17 + release checklist |
| G29 | No MCP/skills surface for Adhan | R10 |
| G30 | No creative drift telemetry | add to nightly eval |

### 2.4 Documentation (S4)

| ID | Gap | Fix |
|---|---|---|
| G31 | Vocab arithmetic 417/418/419 | PF-2 |
| G32 | NEXT says K6 done, CURRENT says not started | R14 |
| G33 | RUNWAY shows Nov gates as ⚪ on 8 Dec | R13 |
| G34 | `CAPABILITIES.md` excludes poetry generation while strategy now includes it | update the axis table |

---

## 3. Coverage matrix — kavithai & katha

Each cell: data / model / decoding / eval. 🔴 missing, 🟡 partial, 🟢 ready.

| Capability | Data | Model | Decode | Eval | Overall |
|---|---|---|---|---|---|
| Complete a couplet in a given metre | 🟡 Thirukkural 1,330 | 🔴 | 🔴 no prosody mask | 🔴 | 🔴 |
| Write free-verse kavithai on a theme | 🟡 MIT kavithai set + Sangam | 🔴 | 🔴 | 🔴 | 🔴 |
| Write a metrical verse (venpā/āsiriyappā) | 🟡 PD classical + analyzer | 🔴 | 🔴 | 🔴 | 🔴 |
| Tiṇai/style-conditioned verse | 🟢 2,687 labels | 🟡 mechanism only | 🟡 tiṇai router | 🔴 | 🟡 |
| Write a 5–8 sentence simple katha | 🔴 no simple-story corpus | 🔴 | 🟡 | 🔴 | 🔴 |
| Write a 500–1,000-word katha | 🟡 PD stories only | 🔴 | 🔴 | 🔴 | 🔴 |
| Revise to a constraint ("make it a venpā") | 🔴 | 🔴 | 🔴 | 🔴 | 🔴 |
| Avoid plagiarism / copyrighted lyrics | 🟡 licence filter exists | n/a | n/a | 🔴 | 🔴 |

**The honest read:** Adhan has *labels* for tiṇai and *analysis* of Sangam, but zero of the
four ingredients for creative generation. This is a new capability axis, not a tuning task.

---

## 4. The creative gap in numbers

| Quantity | Have | Need (simple katha) | Need (rich katha) | Ratio |
|---|---:|---:|---:|---:|
| Licence-clean creative aksharas | ~0.6M (Sangam + Kural, rough) | ~5M | ~50–100M | **8–150×** |
| Simple-story training examples | 0 | 50k–200k (TinyStories-style) | — | — |
| Context (aksharas) | 517 (Fusion) / ~1,600 (nano) | ~2,500 (5 scenes) | ~5,000 (1,000 words) | **5–10×** |
| Parameters | 14.5M | 15–40M | 100–300M | **1–20×** |
| Prosody-aware decode | none | finite-state mask | same | new |
| Human-eval reviewers | 0 | 3 | 3 + adjudicator | new |

**Two facts keep this from being hopeless:**

1. **TinyStories** (Eldan & Li, 2023) showed 2.5M–33M-parameter models write coherent 3–4
   paragraph stories when the corpus is *simple and consistent*. A Tamil "Chinna Katha"
   synthetic corpus is the cheapest path to a 15–40M model that writes simple kathas.
2. **Metre is a finite-state constraint.** A 15–40M model plus a prosody automaton can
   guarantee *valid* verse even when its imagery is weak. Validity is free; beauty is not.

---

## 5. Root causes (fix these, not the symptoms)

1. **The plan optimised for a 26 Dec chat release, then the base was removed.** Fusion has
   no product checkpoint and no creative data because both were out of scope three weeks ago.
2. **Purity and speed are principles, not gates.** Nothing fails CI when a doc tokenizer or
   an unlicensed source slips in, so it already happened once (148 reserved codepoints).
3. **Evaluation is strong where the data is (Sangam/QA) and absent where the product is
   going (creative, multilingual, serving).**
4. **The serving and export paths are demos.** They prove the shape, not the SLO.
5. **Compute is the ceiling.** No GPU, 15 GB RAM (31 GB pending). Every plan must have a
   CPU-only shippable slice; today only the tokenizer and purity work are that slice.

---

## 6. What is *not* a gap (protect these)

- **Akshara correctness**: 0.0% split, 0 unk, 10 scripts, 239 tokenizer tests. This is
  better than any public Tamil tokenizer we found.
- **Sangam structure**: 2,687 tiṇai-labelled docs, poem-level splits, zero overlap. Rare.
- **Discipline**: every headline number has a script; the Agaram/UTH adaptation record; the
  factory RAG format. Do not lose this while adding creative scope.
- **Safety wrapper**: crisis detection + Tele-MANAS footer is a real differentiator.
- **The honesty norm**: "no tokenizer artifact" and "where we lose" are already in the docs.

---

## 7. Sequenced remediation

### 0–30 days (CPU; the only window that can affect 26 Dec)

| Order | IDs | Outcome |
|---|---|---|
| 1 | G1, G2 | Fusion 15M smoke + E0/E1 table → go/no-go |
| 2 | G11, G31, G32, G33 | Purity CI + doc truth; 419 rows everywhere; factory reset |
| 3 | G10, G4 (first slice) | document-masked packing + ingest PD poetry/stories |
| 4 | G5 (first slice) | prosody kernel vendored (Apache-2.0) + metre classifier tests |
| 5 | G6 (first slice) | metre-validity metric on a 200-verse gold set |

### 30–90 days (one rented GPU weekend + CPU)

| Order | IDs | Outcome |
|---|---|---|
| 1 | G8, G9 | INT8/INT4 + parity table; KV cache + streaming + batching |
| 2 | G5, G6, G13 | constrained decoder + best-of-N verifier; anti-plagiarism |
| 3 | G15, G7 | 40M Fusion + "Chinna Katha" corpus; plan→scene→prose |
| 4 | G18, G20 | one extra script + IndicXTREME/grammar eval |
| 5 | G14 | 3-reviewer creative panel, α reported |

### Q2 2027

| Order | IDs | Outcome |
|---|---|---|
| 1 | G12 | 0 CRITICAL safety, refusal SFT |
| 2 | G15 | 300M for rich katha; DPO with prosody verifier |
| 3 | G16/G17 | register + revision capability |
| 4 | G19 | cross-script ablation vs script conversion |

---

## 8. What must be re-scoped or dropped

- **Drop the "chat model by 26 Dec" claim.** No checkpoint and no GPU. Ship the tokenizer
  package, the Fusion ablation, and purity gates.
- **Re-scope "kavithai/katha" as two products**, not one: *verse engine* (constrained,
  small, shippable) and *story engine* (needs 40M+ and a synthetic corpus). Do not promise
  the second on the first's timeline.
- **Do not add a second tokenizer for creative.** Poetry is where the closed alphabet and
  prosody automaton are strongest; a BPE would destroy the metre mask.
- **Do not train on copyrighted lyrics or living authors' prose**, even if a dataset
  exists. `dearprakash/tamil_novels` and the Sujatha story set have no usable licence.

---

## 9. Evidence index

| Claim | Source |
|---|---|
| Fusion code uncommitted, only 400K-char shards | `git status`, `data/final/fusion_shards_test/manifest.json` |
| 419 rows / 107,264 params | `src/adhan_slm/model/fusion.py` |
| 2.02 aksharas/block | `ADHAN_FUSION.md` |
| 0.0% split, 0.286/0.317 tok/akshara | `docs/reports/tokenizer_bench_results.md` |
| 328.4M corpus tokens, 1.33M docs | `docs/corpus/CORPUS_HEALTH.md` |
| 46% packing efficiency (old shards) | `docs/training/CONTINUED_PRETRAIN.md` |
| p50 1,757 ms / p95 2,540 ms | `docs/reports/serving_stage1b.json` |
| Aram 0.13 / 7 CRITICAL | `docs/reports/aram_report_stage1b.json` |
| 2,687 tiṇai labels, 674 verses + 1,847 urai | `docs/corpus/SANGAM_INGEST.md`, `data/final/tinai_labels.jsonl` |
| Creative capability excluded today | `docs/behaviour/CAPABILITIES.md` |
| TinyStories small-model story evidence | Eldan & Li, *TinyStories*, arXiv:2305.07759 |
