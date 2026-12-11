# Pure & fast — end-to-end production plan for a multilingual Adhan

**2026-12-08.** This is the production plan the Fusion prototype needs: one architecture, one
artifact pipeline, one serving stack, and two non-negotiable product properties — **pure**
and **fast** — each defined as a measured gate rather than an adjective.

> **Thesis.** Adhan's only defensible position is *the Tamil-first model that is fully ours
> and cheap enough to run anywhere.* That means: a closed alphabet instead of a borrowed
> tokenizer, block/entropy patches instead of subword merges, an INT4/ternary artifact
> instead of a 1.7B fp16 checkpoint, and a serving path with continuous batching and prefix
> caching instead of a FastAPI thread. Multilingual is the same alphabet with more scripts
> — it must never be a second vocabulary.

Read with: [`ADHAN_FUSION.md`](ADHAN_FUSION.md) · [`MULTILINGUAL_SCOPE.md`](MULTILINGUAL_SCOPE.md) ·
[`CURRENT.md`](../../factory/CURRENT.md) · [`OPEN_SOURCE_RADAR_2026-12.md`](../research/OPEN_SOURCE_RADAR_2026-12.md).

---

## 0. TL;DR

| | Today (measured in this repo) | Target after this plan |
|---|---|---|
| Unit of compute | 1 block ≈ 2.02 aksharas, learned boundaries | entropy/grammar-hybrid boundaries, ≥2.5 aksharas/step |
| Vocabulary | 419 rows (unk + 417 aksharas + EOS) | 419 (Tamil) → ~1.4k (4 Dravidian scripts), still closed |
| Tokens/akshara | 0.286 (v4-64k) / 0.317 (v4-32k) | ≤0.32 at 4-script, ≤0.30 Tamil |
| Packing | continuous stream, **no document mask** on plain shards | document-masked packing, ≥99.9% tokens kept |
| Serving | single-request thread, p50 1,757 ms CPU | continuous batching + paged KV + prefix cache, p50 <300 ms CPU |
| Artifact | fp32 JAX, GGUF scaffold only | INT8 + INT4 + ternary branch, parity-tested |
| Eval | MILU/IndicQA/XNLI + bespoke probes | + IndicXTREME, MultiBLiMP, FLORES/IN22, IndicIFEval |
| Purity | no foreign checkpoint; GPL/unknown-licence data quarantined manually | purity gates in CI, CI fails on violation |

The plan is ~6 workstreams and 20 backlog rows; the first five run **this week on CPU**.

---

## 1. Two promises, made measurable

### 1.1 Purity — six gates

"Pure" is used in three senses at once, and all three are testable. A release that fails any
gate is not an Adhan release.

| # | Gate | Definition | Current | Target |
|---|---|---|---|---|
| P1 | **No foreign artifact** | No borrowed checkpoint, tokenizer, merge table or embedding matrix in the product path. The alphabet is the source of truth | 🟢 Fusion design; ⚪ no product checkpoint yet | 🟢 asserted by a test that the model dir contains no HF tokenizer |
| P2 | **Lossless, unsplit Tamil** | NFC in, byte-exact out; 0.0% of aksharas split; 0 `<unk>` on well-formed Tamil; no silent normalization | 🟢 v4: 0.0% split of 42,611 aksharas; 0 unk | 🟢 regression gate: 0 split, 0 unk on every corpus build |
| P3 | **Licence-clean data** | Every source has a declared licence, a pinned revision and a SHA-256; GPL-3.0/unknown/non-commercial is quarantined or excluded | 🟡 manifest exists; IndicCorp v2 declares no licence tag; GPL corpora avoided ad hoc | 🟢 datasheet generator refuses to emit without licence + hash per source |
| P4 | **No contamination, no PII** | dedup + 3-method leak filter + PII scan counts are published in the datasheet | 🟡 code exists (K11 unwired); no run has produced counts | 🟢 every shard dir states docs-in / dupes / leaks / PII / benchmarks used |
| P5 | **Pure output** | Tamil-script share ≥95% on Tamil turns; no English reasoning leakage; grounded answers cite; unanswerable → refusal | ⚪ | 🟢 eval gate per release |
| P6 | **Reproducible & offline** | Deterministic seeds, shard hashes, config in checkpoint metadata, no telemetry, runs without network | 🟡 checkpoint metadata exists | 🟢 `adhan reproduce <tag>` rebuilds eval + card numbers |

**Why this is brand-critical:** the pitch is *sovereign Tamil*. A single borrowed tokenizer
or an unlicensed corpus breaks the only claim a frontier model cannot copy.

### 1.2 Fast — six budgets

Fast is not one number. The right unit for Adhan is **aksharas per second**, because output
length is measured in Tamil characters, not tokens. Report both.

| # | Budget | Metric | Current | Target |
|---|---|---|---|---|
| F1 | **Tokenizer throughput** | chars/s, Python path / Rust path | 473.7 kchar/s (Python), 2,646 kchar/s (Rust) | Python ≥2M chars/s; Rust ≥10M chars/s (SIMD, no Python per-akshara loop) |
| F2 | **Training packing efficiency** | kept tokens / corpus tokens | old shards 46% (293.5M → 133.6M); new packer continuous | ≥99.9% kept, 0 cross-document attention |
| F3 | **Compute per akshara** | aksharas emitted per trunk step | 2.02 (v4-derived blocks) | ≥2.5 (learned/entropy blocks), without bits/akshara regression |
| F4 | **Prefill / TTFT** | ms to first akshara, 512-akshara prompt, CPU (4 threads) | not measured separately | <100 ms CPU, <30 ms phone |
| F5 | **Decode** | aksharas/s, CPU / phone | not measured (p50 1,757 ms for a full /generate) | ≥20 aksharas/s phone (≈50 tok/s equivalent), ≥40 CPU |
| F6 | **Footprint** | artifact size / RSS | fp32 only (~60 MB at 15M) | ≤30 MB INT4 15M; ≤8 MB ternary; RSS ≤200 MB |

**The conversion rule** (publish it, because every vendor uses a different unit):
`aksharas/s = tokens/s × aksharas_per_block`. A 30 tok/s subword model is ~30 aksharas/s
if it splits nothing; Adhan at 20 aksharas/s with 2.5 aksharas/step is ~50 trunk steps/s.
Never compare "tokens/s" across tokenizers.

---

## 2. The end-to-end reference architecture

```
 SOURCES                DATA PLANE                    SEGMENT PLANE
 ┌──────────┐   ┌────────────────────────┐   ┌───────────────────────────┐
 │ IndicCorp│──▶│ normalise (NFC)        │──▶│ common/scripts.segment    │
 │ FineWeb-2│   │ language ID + Tamil %  │   │  closed alphabet (417)    │
 │ Wikipedia│   │ licence + revision+sha │   │  akshara ids + features   │
 │ Sangam   │   │ MinHash dedup          │   │  block boundaries:        │
 │ Tanglish │   │ 3-method leak filter   │   │   grammar ∪ entropy ∪ v4  │
 │ Madurai  │   │ PII scrub              │   └────────────┬──────────────┘
 └──────────┘   │ register mix/curriculum│                │
                └───────────┬────────────┘                │
                            ▼                             ▼
                  datasheet.json                 shards: ids, block_len,
                  (counts, licences, hashes)     word_start, final_class,
                                                 suffix_id, doc_ids
                                                          │
 MODEL PLANE                                             ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ akshara emb (419) + slot pos + block-local attention  → Level A       │
 │ word_start · final_class · suffix(=ThamizhiMorph)     → Level B gates │
 │ trunk (pre-norm, GQA, RoPE, SwiGLU) at BLOCK granularity              │
 │ heads: next-akshara (tied) · block length · boundary aux · (lang)     │
 └──────────────────────────────┬────────────────────────────────────────┘
                                ▼
 ARTIFACT PLANE        checkpoint → HF/GGUF/ONNX/MLC
 ┌───────────────────────────────────────────────────────────────────────┐
 │ quant ladder: fp32 → int8 → int4 (AWQ/GPTQ) → ternary (BitNet b1.58)  │
 │ QAT at the target width; parity test (token ids + greedy replies)     │
 │ eval at the SHIPPED quant, never fp16-train vs int4-eval               │
 └──────────────────────────────┬────────────────────────────────────────┘
                                ▼
 SERVING PLANE
 ┌───────────────────────────────────────────────────────────────────────┐
 │ OpenAI-compatible API · SSE streaming · continuous batching          │
 │ paged KV · prefix/radix cache · speculative block draft · grammar     │
 │ canary → beta → public, previous artifact one-command rollback        │
 └──────────────────────────────┬────────────────────────────────────────┘
                                ▼
 EVAL + OBSERVABILITY PLANE
 ┌───────────────────────────────────────────────────────────────────────┐
 │ internal probes (bits/akshara, bits/char, sandhi, morphology, tiṇai)  │
 │ external (IndicXTREME, MultiBLiMP, MILU, FLORES/IN22, IndicIFEval)    │
 │ sealed prompt set · Aram safety · human review · TTFT/TPOT/refusals   │
 └───────────────────────────────────────────────────────────────────────┘

 MULTILINGUAL PLANE (cross-cutting): same alphabet, more scripts
 ┌───────────────────────────────────────────────────────────────────────┐
 │ add script → table row (+ shared akshara-slot embedding by cognate)   │
 │ per-language head/adapter (no second tokenizer) · language ID routing │
 │ Tamil regression gate: adding a language may not lower Tamil metrics  │
 └───────────────────────────────────────────────────────────────────────┘
```

### Plane-by-plane status

| Plane | Exists | Gap to production |
|---|---|---|
| Data | scraper, cleaner, MinHash, leak filter, datasheet | gates not wired (K11), no licence enforcement, IndicCorp v2 licence unresolved |
| Segment | `common/scripts.py`, v4 tokenizer, `block_targets()` | block boundaries come from a BPE artifact — contradicts "no tokenizer"; needs arithmetic/entropy boundaries |
| Model | `fusion.py`, `fusion_lm.py`, `train_fusion.py` | no 15M result; Level B uses 30 suffixes not ThamizhiMorph; no doc boundary mask on plain shards |
| Artifact | Orbax checkpoints, GGUF scaffold | weight copy not implemented; no INT8/INT4; no parity test; no ONNX/MLC |
| Serving | FastAPI, rate limit, 503-when-unloaded | no continuous batching, no paged KV, no prefix cache, no streaming, no SLO |
| Eval | Thirukkural, sandhi, morphology, kid prompts, MILU/IndicQA/XNLI, Aram | no grammar benchmark, no translation metric, no sealed set, no eval-at-quant |
| Multilingual | script registry + cognate table | no shards, no ablation, no baseline against script conversion |

---

## 3. What we borrow (and what we refuse)

| Source | What it proves | Borrow | Refuse |
|---|---|---|---|
| **Meta BLT** ([facebookresearch/blt](https://github.com/facebookresearch/blt)) | Patches scale better than tokens; dynamic segmentation by **next-byte entropy**; 8B params / 8T bytes | Entropy-based boundary *targets*; byte/akshara fallback; the "patch" framing | Full byte-level model (Tamil alphabet already removes the need); 8B-scale training |
| **Adhan Fusion** (ours) | Closed 419-row alphabet, learned block length, zero-init gates | Keep as the trunk design | "417/418/419" ambiguity; BPE-derived boundaries as the long-term source |
| **MiniCPM4** ([openbmb/MiniCPM4-8B](https://huggingface.co/openbmb/MiniCPM4-8B)) | Edge model built on **four** dimensions: architecture, data, algorithms, inference; trainable sparse attention; **BitCPM ternary**; Eagle+QAT+speculative | The four-dimension framing; multi-token-prediction training; ternary branch with kill criteria | 8B scale; sparse attention before a long-context requirement exists |
| **BitNet b1.58** ([microsoft/BitNet](https://github.com/microsoft/BitNet)) | Ternary weights: 2.37–6.17× x86 speedup, 55–82% energy reduction, "lossless" at the same width | Ternary **from-scratch** branch (Fusion is already from scratch, so no conversion loss) | Claiming it for a 15M model before an ablation; ternary QAT on a fine-tune |
| **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm)) | PagedAttention, continuous batching, chunked prefill, prefix caching, FP8/INT4/AWQ/GPTQ/GGUF, speculative (n-gram, EAGLE) | The serving feature list as the acceptance test for our server | Adopting vLLM for a 15M JAX model now; the abstractions cost more than the model |
| **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang)) | RadixAttention prefix sharing; SpecForge draft training | Prefix/radix cache for repeated Tamil system prompts | Full framework dependency |
| **llama.cpp** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) | MIT, GGUF, CPU-first, grammar-constrained decoding | GGUF as the phone/desktop artifact; grammar-constrained Tamil output | Assuming Q4 is "the same model" (see parity) |
| **ONNX Runtime GenAI** ([microsoft/onnxruntime-genai](https://github.com/microsoft/onnxruntime-genai)) | Continuous + constrained decoding, speculative, multi-LoRA, int4 CPU/mobile | Mobile path if GGUF is not enough; constrained decoding for structured Tamil | Building a second runtime before one is shipped |
| **MLC-LLM** ([mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm)) | Compile-to-metal/mobile (Vulkan/Metal/WebGPU) | Fallback for iOS/Android if GGUF/ONNX misses the SLO | Compiler work inside the 26 Dec window |
| **Medusa / EAGLE** ([FasterDecoding/Medusa](https://github.com/FasterDecoding/Medusa), [SafeAILab/EAGLE](https://github.com/SafeAILab/EAGLE)) | Draft heads or trained draft models give 2–4× decode without a separate model | **Block draft head**: the block-length head is already a draft; add a speculative block head | A separate draft model at 15M scale (draft ≈ model) |
| **gpt-oss** ([openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)) | MXFP4 post-training quant; **all evals at the shipped quant**; configurable reasoning effort | "Eval at quant" discipline; effort knob (think/no-think) as a serving parameter | MoE complexity |
| **SmolLM3** ([HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)) | 3B, 11.2T tokens, GQA+NoPE, staged curriculum, 64k→128k YARN, **fully open recipe** | Publish the full mixture + configs (Agaram releases weights, not corpus); staged curriculum | 11T-token budget |
| **Sarvam-1** ([sarvamai/sarvam-1](https://huggingface.co/sarvamai/sarvam-1)) | 2B, 4T tokens (2T Indic), fertility 1.4–2.1 tokens/**word**, 4–6× faster than larger models | Competitive target; adopt tokens/word as a *secondary* unit next to tokens/akshara | Their fertility unit is tokens/word — do not compare it to our tokens/akshara |
| **IndicBERT / IndicXTREME** ([AI4Bharat/IndicBERT](https://github.com/AI4Bharat/IndicBERT)) | 20.9B tokens, 24 languages, 9 tasks / 105 eval sets; **IndicBERT-SS** script conversion for lexical sharing | The eval suite; the script-conversion baseline | Treating 278M encoder quality as evidence for a decoder |
| **IndicTrans2** ([AI4Bharat/IndicTrans2](https://github.com/AI4Bharat/IndicTrans2)) | 22-language NMT, MIT, IN22 | Translation lane for SFT; IN22 metric | Training our own NMT |
| **DataTrove / Dolma** ([huggingface/datatrove](https://github.com/huggingface/datatrove), [allenai/dolma](https://github.com/allenai/dolma)) | Reprocess/filter/dedup at scale; Rust Bloom-filter dedup; ODC-BY manifests | Block-based pipeline + licence manifest; Bloom dedup for a second pass | Rewriting our pipeline in a new framework mid-flight |
| **ThamizhiMorph** ([sarves/thamizhi-morph](https://github.com/sarves/thamizhi-morph)) | 38 noun + 18 verb classes, sandhi-aware, generates 15M verbs / 10M nouns, Apache-2.0 | Level B features; morphology probe generation | Hand-maintained suffix tables |

---

## 4. Deep dive 1 — The compute unit: patches, not tokens

Fusion currently derives block boundaries from **Swaram v4**, a BPE artifact. That is a
scaffold, not the design: it means the "tokenizer-free" model still depends on a tokenizer at
data-build time. The production fix is to make boundaries a *computed* property.

Three candidate boundary sources, in increasing order of purity:

| Source | How | Purity | Cost | Risk |
|---|---|---|---|---|
| **A. Swaram v4 spans** (today) | `tokenize_spans()` from the frozen v4 tokenizer | ❌ uses a merge table | free | boundary changes if v4 changes; contradicts the claim |
| **B. Entropy patching** (BLT) | segment where next-akshara entropy spikes; a small model estimates entropy | ✅ no artifact | 1 forward pass over corpus, cacheable | needs a warm-up model; entropy is noisy on short docs |
| **C. Grammar arithmetic** | word start, final-letter class, case-ending completion, syllable weight (நேரசை/நிரையசை) | ✅ deterministic, no model | free (rules) | cannot see discourse-level splits |

**Recommendation: C ∪ B, with A only as a bootstrap.** Concretely:

1. **Bootstrap (now):** keep v4 spans so the 15M ablation can run this week.
2. **Build the arithmetic segmenter:** a `block_rules.py` that proposes boundaries from
   *Tholkaappiyam* prosody (asai) + morphology (ThamizhiMorph suffix completion) +
   word boundary. No model, no artifact, unit-testable. This is the "pure" long-term path and
   it is **cheap**: it is the Level B features already in `fusion.py`, promoted from features
   to boundaries.
3. **Add entropy refinement:** train the 15M model, then use its next-akshara entropy to
   split blocks the grammar keeps whole. This is exactly BLT's idea, applied at akshara
   granularity instead of bytes — and it is a *data* change, not an architecture change.
4. **Kill criterion:** if arithmetic+entropy boundaries make bits/akshara worse than v4 spans
   by >3% at equal compute, keep v4 spans and describe Fusion honestly as "vocabulary-free,
   segmentation-bootstrapped".

**Why this matters for speed:** every extra akshara per block is a ~1/k reduction in trunk
steps for the same text. Moving from 2.02 → 2.5 is a **19% decode speedup at equal quality**
without touching the model. That is cheaper than any kernel work.

**Experiment matrix (CPU-feasible at 15M):**

| Run | Boundaries | Level B | Head | Measure |
|---|---|---|---|---|
| E0 | v4 spans | off (zero gates) | fixed 2 | baseline bits/akshara |
| E1 | v4 spans | on | length head | does Level B earn its keep? |
| E2 | arithmetic | on | length head | does purity cost quality? |
| E3 | arithmetic ∪ entropy | on | length head | the production candidate |
| E4 | v4 spans | on | fixed 2 | fixed-block control |

All four report **bits/akshara and bits/char**, plus boundary F1 on sandhi-joined words and
sandhi agreement. No single metric decides.

---

## 5. Deep dive 2 — The speed stack, layer by layer

Speed is four independent layers. Optimising one while ignoring the others is how projects
ship a fast kernel on a slow pipeline.

### 5.1 Data → training throughput

| Lever | Current | Action | Expected |
|---|---|---|---|
| Packing | continuous, but **no document-boundary mask** on plain shards; old shards 46% waste | carry document ids into the packed stream and mask attention across them (Fusion already uses EOS blocks — make the plain path match) | +2–10% quality at equal tokens; removes a silent impurity |
| Sequence length | 512 | 1,024–2,048 blocks once packed correctly | fewer steps/epoch, better long-range |
| Multi-token prediction | Fusion emits blocks (MTP shape) | keep; supervise block length + aksharas jointly | fewer trunk steps per akshara |
| Optimizer | AdamW | trial **Muon** for the trunk (2B-scale evidence; LLaMA-Factory/Axolotl expose it) | ~1.2–2× step efficiency at small scale (measure, do not assume) |
| Schedule | cosine + warm restart | **WSD** (warmup-stable-decay) so a checkpoint can branch without re-tuning | cheaper experiments |
| Curriculum | single mix | staged: web → classical/Sangam → code-mix/Tanglish at decay (SmolLM3 pattern) | better final mix per token |

### 5.2 Artifact → quantisation

Order matters: **define the shipping width first, then train/evaluate at it.**

| Step | Artifact | Size (15M) | Gate |
|---|---|---|---|
| 0 | fp32 JAX + safetensors | ~60 MB | bits/akshara baseline |
| 1 | INT8 (post-training, per-channel) | ~15 MB | ≤1% bits/akshara regression |
| 2 | INT4 (AWQ or GPTQ) | ~8 MB | ≤3% regression; greedy-reply parity table |
| 3 | **Ternary QAT** (BitNet b1.58), new from-scratch branch | ~3 MB | ≤5% regression at equal tokens; else kill |

**Discipline borrowed from gpt-oss and MiniCPM4:** every published number is measured on the
**shipped quantisation**, and parity is measured, never assumed. Agaram's own parity result
(f16 5/8, Q8_0 5/8, Q4_K_M 0/8 greedy replies) is the honest template — Q4 is a different
model, and the card must say so.

**Ternary is strategically interesting for Adhan specifically** because Fusion is trained from
scratch: there is no fp16 checkpoint to lose, so QAT is a first-class branch, not a retrofit.
BitNet's reported CPU speedups (2.37–6.17×) and 55–82% energy reduction are exactly the
"phone/RPi/offline" target. It is still an experiment with a kill criterion, not a promise.

### 5.3 Serving → latency

Current path: FastAPI → `asyncio.to_thread(generate_text)` → full recompute loop, one request
at a time, semaphore-limited. p50 1,757 ms / p95 2,540 ms on CPU for a short generation.

Minimum production features, in order of payoff:

| Priority | Feature | Why | Acceptance |
|---|---|---|---|
| 1 | **KV cache in the decode loop** | recompute makes decode O(n²) | TTFT flat in output length |
| 2 | **Streaming SSE** (`/v1/chat/completions` stream) | perceived latency; the only latency users feel | first akshara < 300 ms CPU |
| 3 | **Continuous batching** | server throughput under concurrency | 8 concurrent requests ≥4× single-request throughput |
| 4 | **Prefix cache** (system prompt + few-shot) | Tamil system prompts repeat | ≥30% TTFT cut on cached prefix |
| 5 | **Speculative block draft** | the block head already predicts k aksharas; verify with the trunk | ≥1.5× decode with identical output at temp=0 |
| 6 | **Paged KV / radix cache** (vLLM/SGLang shape) | memory under long context | no OOM at 2,048 blocks × 8 sessions |
| 7 | **Constrained decoding** | Tamil script-only / JSON / citation format | 0 non-Tamil tokens in a Tamil-only mode |

Do **not** adopt vLLM/SGLang/TensorRT for a 15M JAX model yet: the framework overhead
dominates. Implement the six features in the existing server, and keep the vLLM feature list
as the **acceptance test**; revisit a framework when the model is ≥1B or multi-tenant.

### 5.4 Client → on-device

| Path | When | Notes |
|---|---|---|
| GGUF + llama.cpp | first phone/desktop demo | MIT, CPU-first, grammar; needs our weight mapping + parity |
| ONNX Runtime GenAI | Android/iOS app integration | int4 CPU/mobile, constrained decoding, multi-LoRA |
| MLC-LLM | if WebGPU/Metal is required | compile path, slower to adopt |
| bitnet.cpp | ternary branch only | 2.37–6.17× CPU; requires a ternary checkpoint |

**One runtime ships; the others are documented fallbacks.** Shipping two is how the export
path stays broken.

---

## 6. Deep dive 3 — Multilingual without impurity

The rule: **the alphabet grows, the vocabulary does not.** Adding Telugu/Kannada/Malayalam
adds akshara rows (~0.6–1.0k per script, ~1.4k for four), not a new BPE table. That keeps P1
(true) while making the model multilingual.

### 6.1 What "shared akshara slot" means concretely

`common/scripts.py` already exposes `cognates()`: ழ → ఴ/ೞ/ഴ etc. The 48-column Dravidian
matrix means the *same phonological akshara* has one slot id per script surface form. Two
designs:

| Design | Mechanism | Purity | Risk |
|---|---|---|---|
| **Shared slot** | one embedding row per phonological akshara; a per-script projection to surface form | ✅ one alphabet | may blur script-specific orthography |
| **Script conversion** (IndicBERT-SS) | transliterate everything to one script, train a normal model | ✅ but loses surface fidelity | cheap, strong baseline |
| **Per-language adapter** | shared trunk + small per-language LoRA/adapter + per-language output head | ✅ | more artifacts to serve |

**Decision:** implement the shared slot, but **benchmark it against script conversion** before
claiming a moat. IndicBERT-SS is the null hypothesis: if converting scripts gets the same
transfer, the architectural claim shrinks to "no tokenizer + closed alphabet" — still real,
but narrower. This is exactly the review finding from the radar.

### 6.2 Multilingual production gates

- **Tamil non-regression:** adding a language may not lower Tamil bits/akshara, sandhi
  agreement, or Sangam tiṇai accuracy by more than 1%.
- **Per-language lossless:** 0% split, 0 unk for every script (the registry already validates
  all ten Brahmic scripts).
- **Language routing:** a fast language ID (ricelang is MIT and already does 25 languages) at
  the edge, so a Telugu request never pays Tamil-only decoding constraints.
- **Data symmetry:** each language must have its own licence manifest and dedup/leak counts.
  A multilingual datasheet with one language's numbers is not a datasheet.
- **Translation lane:** IndicTrans2 (MIT) generates Ta↔En/Indic pairs for SFT; IN22 measures
  it. This is how a small model gets bilingual competence without a foreign base.

### 6.3 The honest ceiling

Multilingual does not fix the data wall. Four Dravidian languages with 164M pure Tamil tokens
means each new language is *smaller*, not additive. The plan therefore stages:
Tamil-only → Tamil+Tanglish → +Telugu (one script, one partner corpus) → +Kannada/Malayalam.
Each stage ships or stops; none is a prerequisite for the Tamil release.

---

## 7. The improvement plan

### 7.1 Phase 0 — this week, CPU only (unblocks everything)

| ID | Task | Exit criterion | Size |
|---|---|---|---|
| PF-1 | Run the 15M Fusion smoke (E0/E1) on 10M aksharas | `docs/reports/fusion_smoke.json`: bits/akshara vs 1.820; block head learned or not | 2–3 d |
| PF-2 | Fix the vocabulary arithmetic everywhere (419 rows; 419×256 = 107,264) | one number in code, docs, card | 1 h |
| PF-3 | Wire dedup + leak filter into the corpus build (K11) and emit counts | datasheet states docs-in/dupes/leaks/PII/benchmarks | 1 d |
| PF-4 | Add a **purity CI test**: no HF tokenizer in product dir; 0 split/0 unk on a fixed Tamil sample | CI fails on violation | 0.5 d |
| PF-5 | Add **document-boundary masks** to plain-shard packing | mask unit test; cross-doc attention impossible | 1 d |
| PF-6 | Add F1/F2/F5 measurements to CI and `adhan status` | numbers in `CURRENT` with a script behind each | 1 d |

### 7.2 Phase 1 — the production spine (2–4 weeks; one rented GPU weekend optional)

| ID | Task | Exit criterion | Size |
|---|---|---|---|
| PF-7 | **Arithmetic boundary segmenter** (`block_rules.py`) + tests | deterministic, no model, 0 artifact; boundary F1 on sandhi set | 3 d |
| PF-8 | E2/E3 ablations: arithmetic vs entropy boundaries | bits/akshara table; kill criterion applied | 3 d |
| PF-9 | **KV cache + streaming SSE** in the API | TTFT flat in output length; first akshara <300 ms CPU | 3 d |
| PF-10 | **Continuous batching + prefix cache** | 8-concurrent throughput ≥4×; cached-prefix TTFT cut ≥30% | 4 d |
| PF-11 | **INT8 export + parity test** (GGUF and/or ONNX) | ≤1% regression; parity table committed | 3 d |
| PF-12 | **INT4 export + parity** | ≤3% regression; greedy parity measured (expect <8/8) | 3 d |
| PF-13 | **Tokenizer as its own package** (`pip install adhan-swaram`, HF card) | installable, CLI, fertility table vs Asai/partha/Agaram | 2 d |
| PF-14 | **Block draft + speculative verify** | ≥1.5× decode at temp=0, outputs identical | 3 d |

### 7.3 Phase 2 — quality & quantisation (Q1 2027)

| ID | Task | Exit criterion | Size |
|---|---|---|---|
| PF-15 | **Ternary QAT branch** (BitNet b1.58) from scratch at 15M | ≤5% bits/akshara regression; CPU aksharas/s vs INT4 | 5 d + GPU |
| PF-16 | **Distil Sarvam-M into Fusion** (inference teacher) | ≥5k verified examples; distillation beats SFT-only on held-out | 1 GPU-day |
| PF-17 | **Eval suite expansion**: IndicXTREME, MultiBLiMP, FLORES/IN22, IndicIFEval | one report, all suites, no-SFT baseline beside each | 3 d |
| PF-18 | **Sealed prompt set + pairwise judge** | 100 prompts unseen until freeze; bootstrap CI | 2 d |
| PF-19 | **ThamizhiMorph Level B** (replace 30-suffix table) | boundary F1 and sandhi agreement improve or hold | 3 d |
| PF-20 | **Tamil + Telugu shard + shared-slot ablation** | Tamil non-regression ≤1%; transfer vs script-conversion baseline | 5 d |

### 7.4 Phase 3 — production release

| Area | Gate |
|---|---|
| SLO | p50 <300 ms / p95 <800 ms CPU for 128-akshara output; phone ≥20 aksharas/s |
| Reliability | canary → beta → public; previous artifact one-command rollback; 5xx <1% |
| Observability | TTFT, TPOT, aksharas/s, refusal rate, bits/akshara nightly, cache hit rate |
| Safety | Aram 0 CRITICAL; crisis footer; Tamil-only mode; no raw-text logging |
| Artifacts | weights + tokenizer package + card + datasheet + eval manifest + parity report |
| Claims | every public number links to a committed script; "where we lose" section present |

### 7.5 Mapping to the current factory

| Factory item | Change |
|---|---|
| K1–K4 (Qwen3 bake-off/SFT/INT4) | **Retired** by the Fusion pivot; keep as history |
| K11 (wire hygiene) | becomes PF-3, **P0** |
| K12 (diagnostics) | keep, run on the first Fusion GPU run |
| K13 (GGUF parity) | becomes PF-11/12, with the measured-drift table |
| 26 Dec artifact | **tokenizer package (PF-13) + Fusion ablation report (PF-1/8) + purity gates (PF-4)** — shippable without a GPU |
| New | PF-7, PF-9, PF-10, PF-14 are the "fast" spine; PF-4/5 the "pure" spine |

---

## 8. Gates in CI (make purity and speed non-optional)

```bash
# purity
adhan purity check --model checkpoints/adhan-fusion --sample data/eval/tamil_1k.txt
#   fails if: any tokenizer.json/hf tokenizer in the dir (P1); any split akshara (P2);
#            any unlicensed source in the datasheet (P3); missing dedup/leak counts (P4)

# speed
adhan bench speed --model checkpoints/adhan-fusion --quant int4 \
  --prompt-len 512 --decode 128 --concurrency 1,8
#   publishes: chars/s tokenizer, aksharas/step, TTFT, aksharas/s, RSS, artifact MB

# honesty
adhan bench parity --jax checkpoints/adhan-fusion --gguf out/adhan-fusion-q4.gguf
#   publishes token-id parity and greedy-reply agreement; no pass/fail — a table
```

Thresholds that fail CI: tokenizer <2M chars/s Python; packing kept <99.9%; Tamil split >0%;
unk >0 on the fixed sample; datasheet missing any of {licence, revision, sha256, dupes,
leaks}; regression >5% bits/akshara vs the last released artifact.

---

## 9. Risks, kill criteria, and what we will not do

| Risk | Trigger | Response |
|---|---|---|
| Block/entropy boundaries hurt quality | E2/E3 >3% worse than v4 spans | keep v4 spans; rename the claim to "vocabulary-free, segmentation-bootstrapped" |
| Ternary QAT degrades a 15M model | >5% regression at equal tokens | ship INT4; keep ternary as a 2027 research line |
| INT4 parity is poor | greedy agreement <5/8 | publish the drift; do not claim parity; keep INT8 for phone |
| Speculative draft is not accepted | <1.3× decode | delete the draft head; the block-length head stays |
| Multilingual dilutes Tamil | Tamil regression >1% | ship Tamil-only; stage the language |
| Serving features cost more than they save | throughput <2× at 8-concurrent | revert to simple worker pool; revisit at ≥1B |
| GPU never arrives | no 15M smoke by 15 Dec | ship the tokenizer package + purity gates only; no model claim |

**We will not:** adopt a foreign base to get multilingual; ship a tokenizer we cannot
re-derive; claim tokens/s without the akshara conversion; evaluate fp16 and ship INT4 without
saying so; build TTS/ASR/OCR; add GPL data to the release mix; publish a model card without
a "known failures" section.

---

## 10. Appendix — measured baseline used above

| Metric | Value | Source |
|---|---|---|
| Vocabulary rows | 419 = unk + 417 aksharas + EOS | `src/adhan_slm/model/fusion.py` (`N_AKSHARA`) |
| Embedding params at d=256 | 107,264 | 419 × 256 |
| Aksharas/block on SFT v0 | 2.02 | `ADHAN_FUSION.md` |
| Tokens/akshara, v4 | 0.286 (64k) / 0.317 (32k) | `docs/reports/tokenizer_bench_results.md` |
| Aksharas split | 0.0% of 42,611 | same |
| Corpus | 1.33M docs · 1.05B chars · 328.4M Swaram tokens | `docs/corpus/CORPUS_HEALTH.md` |
| Old packing efficiency | 46% (133.6M / 293.5M) | `docs/training/CONTINUED_PRETRAIN.md` |
| Serving latency (Stage 1b, CPU) | p50 1,757 ms · p95 2,540 ms | `docs/reports/serving_stage1b.json` |
| Tokenizer throughput | 473.7 kchar/s Python · 2,646 kchar/s Rust | `docs/tokenizer/WHITEPAPER_SWARAM.md` |
| Aram baseline | 0.13 · 7 CRITICAL | `docs/reports/aram_report_stage1b.json` |
| bits/akshara (Stage 1b) | 1.820 | `docs/reports/eval_report_nano_stage1b.json` |

**External references** are linked in §3. Star counts and licences were checked 2026-12-08;
re-check before reuse. All external repos cited are MIT/Apache-2.0 except where noted.
