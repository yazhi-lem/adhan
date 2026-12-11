# Open-source Tamil/Indic radar — 30 projects, 3 deep-dives, and a plan review

**Date:** 2026-12-08 · **Scope:** desk research against live GitHub/HF metadata and READMEs
(not hands-on execution of each repo) · **Question:** what should Adhan learn, and what in
[`factory/CURRENT.md`](../../factory/CURRENT.md), [`NEXT.md`](../../factory/NEXT.md),
[`RUNWAY.md`](../../factory/RUNWAY.md) and [`ADHAN_FUSION.md`](../strategy/ADHAN_FUSION.md)
survives contact with the field?

> Star counts and licences were fetched from the GitHub API on 2026-12-08 and will drift.
> Licence is the *repo* licence; model weights and datasets can differ and are called out
> where that matters. Nothing here is a benchmark we ran — it is evidence about other
> people's claims, used to decide what we test ourselves.

---

## 1. The radar — 30 projects

| # | Project | ★ | Licence | Category | What it is | Take for Adhan |
|---|---|---:|---|---|---|---|
| 1 | [abhinand5/tamil-llama](https://github.com/abhinand5/tamil-llama) | 335 | GPL-3.0 | Tamil LLM | LLaMA-2 7B/13B + 16k Tamil tokens, LoRA, GGUF, later Gemma-2B; Telugu/Malayalam follow-ons | Most-starred Tamil LLM got there through **GGUF + Spaces**, not novelty. Its benchmark table is the English Open LLM Leaderboard, i.e. no Tamil evidence. GPL code + Llama weights → reference only |
| 2 | [Murai-Labs/Agaram2.5b](https://github.com/Murai-Labs/Agaram2.5b) | 20 | Apache-2.0 | From-scratch Tamil LM | 2.5B, 64k byte-BPE, 50B tokens, 8×H100, GGUF + parity tests, sealed eval set | The **disclosure template** to copy (see deep-dive 1). Also proof that from-scratch quality ≠ stars |
| 3 | [kriyaetive/mozhi-model](https://github.com/kriyaetive/mozhi-model) | 1 | Apache-2.0 | From-scratch Tamil LM | ~3.3M GPT, char/akshara/BPE tokenizers, bits/char metric, corpus builder, web UI | Closest prior art to Fusion's akshara premise; akshara = −36% tokens, **2.23 vs 2.35 bits/char** (deep-dive 2) |
| 4 | [vanangamudi/tamil-lm2](https://github.com/vanangamudi/tamil-lm2) | 52 | GPL-2.0 | Tamil LM | Early Tamil MLM/LM (masked + causal experiments) | Historical baseline; GPL-2.0 → no code reuse |
| 5 | [adithyab94/Attiri](https://github.com/adithyab94/Attiri) | 6 | GPL-3.0 | Tamil instruction model | Alpaca/LLaMA-style Tamil instruction tuning | SFT recipe reference; GPL-3.0 blocks vendoring |
| 6 | [AI4Bharat/Indic-BERT-v1](https://github.com/AI4Bharat/Indic-BERT-v1) | 297 | MIT | Indic encoder | 278M BERT, 11 Indic languages + Indian English | Free classifier baseline for the Tanglish political filter (replaces a MuRIL dependency) |
| 7 | [AI4Bharat/IndicBERT](https://github.com/AI4Bharat/IndicBERT) | 125 | MIT | Indic encoder + benchmark | IndicBERT-v2 (MLM/TLM/back-translation/**script-sharing**) + IndicXTREME (9 tasks) + IndicCorp v2 | **Adopt IndicXTREME wholesale**; IndicBERT-SS is external validation of multi-script lexical sharing |
| 8 | [AI4Bharat/IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) | 505 | MIT | Translation | 22-language NMT, 1.3B/3.3B, distillation recipe, IN22 eval | Translation lane for SFT (~20% of Agaram's SFT tokens); IN22 as a Ta↔En metric |
| 9 | [AI4Bharat/IndicVoices](https://github.com/AI4Bharat/IndicVoices) | 26 | CC-BY-4.0 (dataset) | Speech data | 7,000+ hours, 22 languages, read+spontaneous | Speech corpus for ASR/TTS in `yazh-unity` and `illakiya` — do not record our own |
| 10 | [AI4Bharat/IndicWav2Vec](https://github.com/AI4Bharat/IndicWav2Vec) | 123 | MIT | Speech encoder | SSL speech pretraining/fine-tuning for 40+ Indic languages | ASR backbone if the pet needs Tamil voice input |
| 11 | [AI4Bharat/indic-llm-eval-suite](https://github.com/AI4Bharat/indic-llm-eval-suite) | 5 | unstated (check) | Eval harness | Indic LLM eval incl. IndicIFEval, context utilisation | Reuse the harness instead of growing `bench/tamil-bench` alone |
| 12 | [Ailaysa/Asai-Tokenizer](https://github.com/Ailaysa-Technologies/Asai-Tokenizer) | 4 | MIT | Tamil tokenizer | Fast Tamil tokenizer shipped as the PyPI package `ailaysa` | Distribution lesson: **the tokenizer is its own installable product** |
| 13 | [barryallen16/partha-tamil-tokenizer](https://github.com/barryallen16/partha-tamil-tokenizer) | 2 | MIT | Tamil tokenizer | Rust BPE seeded with 1,135 conjunct stems; claims 50.2% fewer tokens than OpenAI | The most direct competitor to our fertility claim — benchmark it before quoting 0.286 |
| 14 | [1322Guru/akshara-tokenizer](https://github.com/1322Guru/akshara-tokenizer) | 1 | NOASSERTION (check) | Akshara tokenizer | Akshara-aware SentencePiece for **six Brahmic scripts** | Closest prior art to the cross-script half of Fusion's moat; read before publishing "first" |
| 15 | [Chariot-AI/indic-shift](https://github.com/Chariot-AI/indic-shift) | 16 | Apache-2.0 | Indic tokenizer | Script-partitioned Indic tokenizer aimed at "script starvation" | Its framing (script starvation) is a cleaner name for the token tax; compare vocab budgets |
| 16 | [ltrc/indic-tokenizer](https://github.com/ltrc/indic-tokenizer) | 5 | MIT | Indic tokenizer | IIIT-H LTRC tokenizer for Indian scripts | Academic baseline; permissive |
| 17 | [kaunghtetsan275/ricelang](https://github.com/kaunghtetsan275/ricelang) | 42 | MIT | Multilingual NLP toolkit | Language ID (25 languages, P@1 99.85%) + 24 BPEs + CLIs + docs site + demo server | The **packaging/CLI/docs pattern** Tamil tooling usually lacks. Also a ready Tanglish/Indic language-ID front end |
| 18 | [Ezhil-Language-Foundation/open-tamil](https://github.com/Ezhil-Language-Foundation/open-tamil) | 294 | MIT | Tamil NLP toolkit | The de-facto reference: transliteration, sandhi checker, stemmer, tokenizer, Thirukkural data | External **oracle** for sandhi/morphology; MIT, so selective vendoring is safe |
| 19 | [sarves/thamizhi-morph](https://github.com/sarves/thamizhi-morph) | 22 | Apache-2.0 | Morphology | FST analyser/generator: 80K nouns, 38 noun classes, 18 verb classes, sandhi-aware; generates 15M verbs / 10M nouns | **Replaces Fusion's 30-suffix toy table with real morphology**; also a free SFT/eval data generator (deep-dive 3 note) |
| 20 | [sarves/thamizhi-pos](https://github.com/sarves/thamizhi-pos) | 10 | Apache-2.0 | POS tagging | Neural Tamil tokeniser + POS tagger | Context features for Level B (does this block *complete* a case ending, given POS?) |
| 21 | [thamizha/thamizha-solthiruthi](https://github.com/thamizha/thamizha-solthiruthi) | 29 | unstated | Spellcheck | Hunspell Tamil spellchecker | Typo/noise augmentation and a spell-quality probe; check dictionary licences before use |
| 22 | [AshokR/TamilNLP](https://github.com/AshokR/TamilNLP) | 73 | Apache-2.0 | Tamil NLP | Tamil programs, tools and data (sandhi, word splitting) | Compare punarchi implementations; Apache-2.0 |
| 23 | [neechalkaran/VaaniNLP](https://github.com/neechalkaran/VaaniNLP) | 6 | GPL-3.0 | Tamil NLP | Tamil NLP library | GPL-3.0 → reference only |
| 24 | [ajithalbus/TamilCorpus](https://github.com/ajithalbus/TamilCorpus) | 12 | GPL-3.0 | Corpus | 58M-word open Tamil corpus | Volume reference, **but GPL-3.0 data** — cannot enter a permissive release without a licence decision |
| 25 | [psankar/korkai](https://github.com/psankar/korkai) | 22 | unstated | Corpus builder | Reproducible Tamil crawler over WordPress/Blogger/Wikipedia dumps | Same pattern as Adhan's scraper; the hard part is the scraped text's licence, not the code |
| 26 | [gokulkarthik/text2speech](https://github.com/gokulkarthik/text2speech) | 58 | unstated (models on Bhashini) | TTS | FastPitch + HiFi-GAN for 13 Indian languages incl. Tamil (ICASSP 2023) | Do not build Tamil TTS; integrate and record the model licence |
| 27 | [aaivu/EmoTa](https://github.com/aaivu/EmoTa) | 29 | NOASSERTION (check) | Speech emotion | 936 utterances, 22 native speakers | Emotion signal for the `yazh-unity` pet; verify dataset terms |
| 28 | [bhashini-ai/g2p](https://github.com/bhashini-ai/g2p) | 13 | Apache-2.0 | G2P | Grapheme-to-phoneme for Tamil/Kannada, TTS front end | Also useful for Tanglish normalisation and pronunciation lexicons |
| 29 | [gnana70/tamil_ocr](https://github.com/gnana70/tamil_ocr) | 99 | MIT | OCR | Scene-text Tamil OCR (~95% claimed), HF Space | Digitise Tamil books for the corpus without writing an OCR stack |
| 30 | [sarvamai/skills](https://github.com/sarvamai/skills) | 75 | Apache-2.0 | Distribution | Agent Skills + spec for driving Sarvam APIs; pairs with `sarvam-mcp` | The competitor ships **skills + MCP**, not just weights. Adhan has `yazhi-skills` but no model MCP |

**Watchlist beyond 30** (real, relevant, not yet worth a row):
`sarvamai/sarvam-mcp` (MIT) · `oligoglot/theedhum-nandrum` (Apache-2.0, Tanglish/Tamil sentiment —
free eval baseline) · `Luxshan2000/dravida-kavacham` (abuse detection) · `thamizha/visaineri`
(Tamil grammar/prosody parser) · `neyakkoot/Tamil_Tokenizer_vers.2` · `IndianRoboticsOrganization/KuttyTTS` ·
`aaivu/Tamizhi-Net-OCR` · `mayooresan/Android-TamilUtil` (TSCII/TAB conversion) ·
`vijayanandrp/Thirukkural-Tamil-Dataset` · `MBadriNarayanan/TamilASR` · `notAI-tech/Anuvaad`.

---

## 2. Deep-dive 1 — Agaram 2.5B: the disclosure bar, not the model

Adhan already recorded Agaram's tokenizer and quality numbers
([`agaram_reading_2026-11-05.md`](../reports/agaram_reading_2026-11-05.md),
[`AGARAM_AND_UTH_ADAPTATIONS.md`](../AGARAM_AND_UTH_ADAPTATIONS.md)). What the README adds
that we have **not** absorbed is the release *discipline*:

1. **Data accounting is a number, not an adjective.** `87.7M → 61.3M` documents after
   MinHash, then `42,001` documents removed for overlapping 20 benchmark/eval sets. Adhan
   has the code for both (K11) but no published count. A datasheet without those three
   numbers is below the current public bar, not above it.
2. **The eval table has a "what this shows" paragraph that includes losses.** Belebele
   Tamil 28.4 vs Sarvam-1 58.3, MMLU 25.0 vs 32.6 — reported side by side with the wins
   (translation, MultiBLiMP grammar 98.7). Adhan's `RUNWAY` ship bars are stricter on
   safety but have no "here is where we lose" section.
3. **Selection protocol is pre-declared.** 100 human prompts sealed until the checkpoint
   was frozen; pairwise LLM judge with bootstrap intervals; a pre-set "clear win against
   both" rule that *was not met*, and they say so. This is the single best template for
   Kutty/Fusion release notes.
4. **Train/test leakage is disclosed per lane.** IN22-Conv generic lines appear in SFT
   chat rows; they publish both the contaminated score (42.0/45.5) and the row-filtered
   score (42.1/45.8).
5. **Quantisation parity is measured, not assumed.** Token parity across 961 texts; greedy
   reply agreement f16 5/8, Q8_0 5/8, **Q4_K_M 0/8**. Adhan's K13 (GGUF parity) should
   copy this shape and adopt the same conclusion: Q4 is not "the same model", it is a
   measured drift.
6. **Cost and hardware are stated** (8×H100, ~50B tokens, ~$4.8k). That number is the
   honest denominator for any "we can do it cheaper" claim.

**What not to copy:** the corpus is not released, so "Apache-2.0" covers code+weights but
not reproducibility. Adhan's advantage can be a *released, licensed* Tamil corpus manifest
plus reproducible shard scripts — the thing Agaram cannot offer.

**Concrete consequence for the plan:** K11/K12 stop being "stretch" work. They are the
minimum for a credible 26 Dec card.

---

## 3. Deep-dive 2 — Mozhi: the akshara thesis at toy scale, and the metric that matters

Mozhi is a ~3.3M-parameter, readable GPT with three tokenizers (char, akshara, BPE) and a
built-in bits/char calculation. On the bundled Thirukkural:

| | char | akshara |
|---|---:|---:|
| vocabulary | 64 | 258 |
| tokens in corpus | 571,134 | 365,637 (**−36%**) |
| chars/token | 1.00 | 1.56 |
| **bits/char** | 2.35 | **2.23** |

Three findings that bear directly on Fusion:

1. **Akshara units buy real compression even without a merge table.** −36% sequence
   length on classical Tamil with a 258-row vocabulary. This is an independent,
   reproducible confirmation of the *direction* of Adhan's akshara argument — at 1/100th
   the scale and with no hand-written sandhi rules.
2. **The honest metric is bits/char, not perplexity.** Mozhi's own conclusion — "val loss
   bottoms out near iter 3000, and a *bigger* model does *worse*; on a 571K-char corpus the
   data, not the model size, is the ceiling" — is the same wall Adhan's
   `CAPABILITIES.md` predicts (data, not params). Fusion's kill criteria are expressed in
   **bits/akshara**; Mozhi shows the cross-check (bits/char) is cheap and makes the
   tokenizer comparison honest. Adhan should report both: bits/akshara for tokenizer
   accounting, bits/char for cross-model comparison.
3. **A tiny model's loss can be worse than a BPE model's despite fewer tokens.** Mozhi's
   akshara win is 5% at 3.3M params. It does **not** show that akshara beats BPE; BPE-512
   reached 1.99 bits/char. That is the exact risk Fusion's kill criterion (fixed 2–3
   akshara blocks vs learned block head) is designed to catch — and Mozhi is evidence that
   the *tokenizer* is not where the win is; the *trunk* has to earn it.

**What Mozhi has that Adhan does not:** `mozhi corpus --sources indiccorp,wikipedia_api,madurai`
builds a corpus **and a licence manifest** in one command, and `mozhi info` reports the
device. Adhan's corpus tooling is more capable but not one command with a manifest. That is
a small, high-leverage DX change.

---

## 4. Deep-dive 3 — AI4Bharat: the reusable public infrastructure

AI4Bharat is not a Tamil project; it is the public layer Tamil work should stop rebuilding.

- **IndicXTREME** (via `IndicBERT`) gives nine tasks with Tamil splits: IndicCOPA,
  IndicQA, IndicXParaphrase, IndicSentiment, IndicXNLI, Naamapadam (NER), MASSIVE,
  FLORES, plus retrieval. Adhan's `bench/tamil-bench` covers MILU, IndicQA, XNLI — i.e.
  **roughly a third of an existing, citable suite**. The missing pieces that matter most
  for our pitch are **IndicCOPA** (reasoning) and **MultiBLiMP/grammar** (Thamizhi-adjacent).
- **IndicCorp v2** is already ~72% of Adhan's archive (`CORPUS_HEALTH.md`) and 41.5% of the
  proposed mix (`DATA_WEIGHTING.md`). The radar finding is not "use it" — it is that the
  HF dataset card does **not** declare a licence tag. Adhan ships a datasheet that names
  source licences; this source cannot be named as clean until that is resolved.
- **IndicBERT-SS** converts Indic scripts to Devanagari before MLM "to encourage better
  lexical sharing among languages". That is a *much simpler* mechanism than Fusion's
  shared akshara-slot embedding and it reportedly works. Consequence: the cross-script
  moat in `MULTILINGUAL_SCOPE.md` §2 must be benchmarked against a **script-converted BPE
  baseline**, not asserted. If script conversion gets most of the transfer for free, the
  architectural claim shrinks to "no tokenizer + closed alphabet", which is still real but
  narrower.
- **IndicTrans2** (MIT, 1.3B/3.3B, IN22) is the cheapest way to build the translation lane
  that was ~20% of Agaram's SFT tokens, and IN22 is a Tamil-specific metric Adhan lacks.
- **IndicVoices** (CC-BY-4.0) + **IndicWav2Vec** (MIT) + **bhashini g2p** (Apache-2.0) mean
  the speech half of `yazh-unity`/`illakiya` does not need original data collection.
- **ThamizhiMorph** (Apache-2.0) is the morphology upgrade: 38 noun classes, 18 verb
  classes, 80K nouns, sandhi-aware, and it *generates* 15M verbs / 10M nouns. Fusion's
  Level B currently uses `morphology.SUFFIXES` (30 suffixes, 5 classes). Swapping that for
  ThamizhiMorph-derived features is a deterministic, label-free upgrade — and the
  generator can produce morphology probes and SFT items Adhan currently hand-writes.

**The licence split to internalise:** the most-starred Tamil LLM/corpus repos are GPL-3.0
(tamil-llama, Attiri, TamilCorpus, VaaniNLP). The reusable infrastructure is
MIT/Apache-2.0 (AI4Bharat, Agaram, open-tamil, ThamizhiMorph, ricelang, g2p, tamil_ocr).
Adhan is MIT: every "we should reuse X" must pass that filter first.

---

## 5. Cross-cutting learnings (what the field agrees on)

1. **Every serious Tamil project's bottleneck is verified data, not architecture.**
   Agaram 50B tokens; Adhan ~328M Swaram tokens (~164M pure Tamil). That is a ~150–300×
   gap. Fusion's own honest-risk section says it. No tokenizer trick closes it.
2. **Tokenizers are crowded; tokenizer-free is not.** At least seven Tamil/Indic
   tokenizer projects exist now. None ships a model with no vocabulary artifact. Fusion's
   defensible claim is **architectural** ("merges move into the model"), not "we compress
   Tamil best" — because a Tamil BPE already reaches 0.346 and Agaram 0.418.
3. **The strongest public claims are the ones with losses attached.** Agaram, IndicBERT and
   Mozhi all publish where they fail. Adhan's `RUNWAY` ship bars are excellent but the
   public card has no "known failures" section.
4. **GGUF + a demo Space drives adoption more than novelty.** 335★ for a LoRA fine-tune vs
   20★ for a from-scratch 2.5B. Package early.
5. **Morphology is a solved-ish public resource we are under-using.** ThamizhiMorph +
   ThamizhiPOSt + open-tamil give sandhi, POS, 38 noun classes and 18 verb classes under
   permissive licences. Fusion Level B is hand-rolled next to that.
6. **Grammar evaluation exists and is free.** MultiBLiMP-Tamil (Agaram: 98.7/99.0) is the
   most on-brand external benchmark for a "classical grammar" pitch, and Adhan does not run
   it.
7. **Script conversion is the cheap version of cross-script transfer.** IndicBERT-SS.
   Benchmark against it before claiming the akshara-slot moat.
8. **Speech/OCR/TTS are integration problems, not research problems.** IndicVoices,
   IndicWav2Vec, Bhashini G2P/TTS, tamil_ocr. Building them in-repo would be waste.
9. **Agent-skill/MCP distribution is now a vendor behaviour.** Sarvam ships `skills` (75★)
   + `sarvam-mcp`. Yazhi has 86 skills but no Adhan MCP server.
10. **Licence hygiene is a real differentiator.** GPL Tamil data/code is common and viral.

---

## 6. Review against the existing plan

### 6.1 What the radar confirms (keep, and say it louder)

| Plan claim | External evidence | Verdict |
|---|---|---|
| Akshara/block units are a legitimate modelling choice | Mozhi −36% tokens, 258-row vocab, 2.23 vs 2.35 bits/char | ✅ Confirmed at toy scale; **not** proof of a win over BPE |
| A licence-clean Tamil tokenizer exists (Agaram 0.418) | Agaram Apache-2.0, plus partha/Asai/akshara-tokenizer/indic-shift | ✅ Confirmed and **more crowded than CURRENT implies** |
| Data, not params, is the binding constraint | Agaram 50B vs our 328M; Mozhi "data is the ceiling" | ✅ Strongly confirmed |
| Small models should be grounded/retrieval-first | Mozhi, IndicQA/IndicXTREME structure | ✅ Confirmed |
| Classical grammar as a differentiator | ThamizhiMorph/open-tamil exist but are not in any LLM; MultiBLiMP is a ready metric | ✅ Real, **and currently unexploited** |
| Aram safety harness is differentiating | Only theedhum-nandrum/DravidaKavacham nearby, neither an LLM safety gate | ✅ Genuinely differentiated — publish it |

### 6.2 What it contradicts or weakens

| Plan claim | Problem | Evidence |
|---|---|---|
| "The vocabulary is the alphabet" is a moat | `1322Guru/akshara-tokenizer` already does akshara-aware tokenization for **six** Brahmic scripts; Mozhi ships akshara vs char vs BPE. Novelty must be stated narrowly: *no frozen artifact + learned block boundaries inside the trunk*, not "akshara tokens" | 14, 3 |
| Cross-script shared akshara slots are a moat | IndicBERT-SS gets lexical sharing by converting scripts to Devanagari — far simpler. The moat needs an ablation against that baseline | 7 |
| Tokenizer advantage is defensible | partha claims 50.2% fewer tokens than OpenAI in Rust; Asai ships on PyPI; partha/Asai/indic-shift will be compared to us whether we like it or not | 12, 13, 15 |
| 26 Dec Kutty v1 release is the critical path | As of 8 Dec, Fusion work is **uncommitted** (`fusion_lm.py`, `train_fusion.py`, `build_fusion_shards.py`), the only shards are a 400K-char test build, and there is **no 15M smoke result**. There is no GPU. 18 days remain | local git status + `data/final/fusion_shards_test/manifest.json` |
| Fusion Level B is grounded in classical grammar | 30 suffixes / 5 classes vs ThamizhiMorph's 38 noun + 18 verb classes and sandhi-aware generation | 19 |
| Eval is sufficient | MILU/IndicQA/XNLI only; no IndicCOPA, no MultiBLiMP grammar, no IndicIFEval, no FLORES/IN22 | 7, 8, 11 |

### 6.3 Documentation defects found while reviewing (these matter in this repo)

1. **Contradiction:** `NEXT.md` preamble says "K6 (Tanglish freeze) is already done"; `CURRENT.md` §4 lists K6 as "not started". One of them is wrong, and the plan is now unreadable on that row.
2. **Stale milestones:** `RUNWAY.md` still shows 5/10/14 Nov gates as ⚪; the calendar is 8 Dec.
3. **Vocabulary arithmetic is inconsistent:** `ADHAN_FUSION.md` says "417 rows", the cost table says "418", the manifest says `n_akshara: 419`, and the code computes `len(AKSHARAS)+2 = 419`. The parameter claim "417 × d_model at d=256 is 107,008" is wrong on both counts: 417×256 = 106,752, 418×256 = 107,008, **419×256 = 107,264** (what `fusion.py` actually reports). This is the one class of defect the repo says it will not tolerate.
4. **`CURRENT.md` "Done last iteration" is still dated 9 Nov** while Fusion code advanced to 8 Dec. The plan lags the tree.
5. **`NEXT.md` still contains Qwen3 tasks (K14/K15) and a Kutty preamble** that the 9 Nov re-scope says are superseded, but they are not marked as such in the table.

### 6.4 The timeline reality check

The 26 Dec artifact was defined as a *tokenizer-free claim*, not a 1.7B model
(`ADHAN_FUSION.md` step 5). That is the only thing that can still ship, and only if the
15M smoke runs this week. The cheapest credible 26 Dec package is therefore:

- **the Swaram v4 tokenizer as a pip + HF artifact** (0.286/0.317 tok/akshara, 0.0% split,
  licence-clean, with a fertility table against Asai/partha/Agaram),
- **the Fusion ablation report** (block head vs fixed blocks, bits/akshara *and*
  bits/char, Level B on/off),
- **the Aram + MultiBLiMP + IndicXTREME rows we can actually run**, and
- **a model card that states what did not work.**

That is shippable without a GPU. A chat model is not, and the cut list in `RUNWAY.md`
should be applied now rather than in the last week.

---

## 7. Proposed plan deltas

Ordered by cost/benefit. Each is written so it can become a factory row.

| # | Change | Why (radar) | Where it lands | Size |
|---|---|---|---|---|
| R1 | **Run the Fusion 15M smoke and publish the kill-criterion result this week**, even if negative | Step 2 is the only gate that decides whether 26 Dec means anything | NEXT (new Fusion row) | 2–3 d CPU |
| R2 | **Fix the vocabulary arithmetic (419 rows, 107,264 params) and pick one number everywhere** | Repo's own rule: every number cites source | ADHAN_FUSION, CURRENT | 1 h |
| R3 | **Add MultiBLiMP-Tamil + IndicCOPA + IndicIFEval + FLORES/IN22 to the eval manifest** | Free, citable, on-brand grammar/reasoning evidence | `bench/tamil-bench`, RUNWAY ship bars | 1–2 d |
| R4 | **Benchmark the Swaram v4 claim against Asai, partha, akshara-tokenizer, indic-shift, Agaram** on the frozen corpus | Our 0.286 is only meaningful relative to the field | `scripts/benchmark_bases_tokenizers.py` + report | 1–2 d |
| R5 | **Replace Level B's 30-suffix table with ThamizhiMorph-derived features**, and use its generator for morphology probes | 38 noun + 18 verb classes, sandhi-aware, Apache-2.0 | `fusion.py`, `morphology.py`, eval | 3–4 d |
| R6 | **Publish dedup/leak counts (K11) before any Fusion/Card release** | Public bar set by Agaram | corpus build + datasheet | 1 d |
| R7 | **Ship the tokenizer as its own package** (`pip install` + HF card + CLI), independent of the model | Asai/ricelang/mozhi pattern; survives a Fusion failure | new `tokenizer/` packaging | 2–3 d |
| R8 | **Add a GGUF/quant parity test with a measured-drift table** (copy Agaram's 961-text + greedy-reply shape) | Q4_K_M parity 0/8 is the honest result | `scripts/gguf_parity.py`, K13 | 2 d |
| R9 | **Benchmark cross-script transfer against a script-converted BPE baseline** (IndicBERT-SS hack) before claiming the akshara-slot moat | Simpler mechanism may capture most of the gain | MULTILINGUAL_SCOPE §2, research | 2–3 d |
| R10 | **Add an Adhan MCP server + skills** for the model/tokenizer | Sarvam ships skills + MCP; Yazhi has skills but no model MCP | `yazhi-api` / `yazhi-skills` | 2–3 d |
| R11 | **Add a "known failures / where we lose" section to the ship bars and model card** | Every credible peer does it | BENCHMARK_RELEASE_CHECKLIST | 0.5 d |
| R12 | **Resolve IndicCorp v2 licence before naming it in a datasheet** | HF card declares no licence tag | corpus datasheet | 0.5 d |
| R13 | **Reset RUNWAY to the actual date and mark the Nov gates with their real status** | Plan credibility | RUNWAY | 0.5 h |
| R14 | **Reconcile the NEXT/CURRENT K6 contradiction and archive the Qwen3 rows explicitly** | Plan is currently self-contradictory | NEXT, CURRENT | 0.5 h |

**Do not do:** write a new tokenizer; build TTS/ASR/OCR; re-run dedup on shipped shards;
add GPL-3.0 data to the release mix without a recorded licence decision; claim "first
Tamil akshara tokenizer" (1322Guru and Mozhi exist).

---

## 8. Method and reproducibility

Commands used (2026-12-08):

```bash
# discovery: 30+ GitHub search queries, deduplicated by hand
curl -s "https://api.github.com/search/repositories?q=tamil+llm&sort=stars&per_page=15"

# per-repo stars/licence
curl -s "https://api.github.com/repos/<owner>/<repo>" | jq '.stargazers_count, .license.spdx_id'

# dataset licence
curl -s "https://huggingface.co/api/datasets/ai4bharat/IndicVoices" | jq '.cardData.license'
```

Caveats: READMEs are self-reported; no repo beyond Agaram was executed; star counts are a
popularity proxy, not quality; "NOASSERTION"/"unstated" licences must be read by a human
before any code is copied.
