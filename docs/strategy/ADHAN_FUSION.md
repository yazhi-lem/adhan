# Adhan Fusion — the vocabulary is the alphabet; merges move into the model

**2026-11-09.** This replaces the Kutty plan (a Qwen3-1.7B fine-tune, recorded in
[`KUTTY_FAST_PATH.md`](KUTTY_FAST_PATH.md), now superseded). Adhan Fusion is not a
fine-tune of anybody's checkpoint and it has no tokenizer artifact to freeze.

## The one-sentence design

**A merge is a decision the model should make, not a table it obeys.** The model's
vocabulary is the Tamil alphabet (**419 embedding rows**: 0 = unk/pad, 1–417 = the closed
alphabet, 418 = EOS); the "token" is a *block* of 1–8 aksharas computed by a small akshara
encoder inside the stack, trained on boundaries that Swaram v4 already gives us for free.

Three consequences, all structural rather than hoped for:

1. **No vocabulary freeze, ever.** Swaram v4's merge table is initialisation, not identity.
   A later, better segmentation changes training targets — it does not invalidate a
   checkpoint or an embedding matrix.
2. **No akshara is ever split, and no Tamil word is ever `<unk>`.** The alphabet is closed
   (417 symbols: 322 Tamil aksharas + word mark + 94 printable ASCII), and the model
   *emits* aksharas, so the 0.0%-split property we measured becomes a property of the
   architecture.
3. **The parameter budget goes to the trunk.** 419 × `d_model` at `d_model=256` is **107,264**
   parameters for the entire vocabulary — 1/76 of Swaram v4-32k's embedding and 1/362 of
   Qwen3's 151,936-row matrix. A 1.7B-parameter model built this way has ~1.4B parameters
   doing language work, not lookup.

## Why this is defensible right now (all measured in this repo)

| Fact | Number | Source |
|---|---|---|
| Swaram v4 tokens per akshara | 0.286 (64k) / 0.317 (32k) | `docs/reports/tokenizer_bench_results.md` |
| Aksharas split by a token boundary | **0.0%** of 42,611 | same |
| Corpus aksharas outside the inventory | 0.015% (all malformed artefacts) | `docs/reports/swaram_v4_tokenizer_2026-11-09.md` |
| Aksharas per block (v4 on SFT v0) | **2.02** | `sft_v0_sangam/train.jsonl`, 3.36M aksharas / 1.67M tokens |
| A 2,048-block context | 4,128 aksharas ≈ 1,376 Tamil words | derived |
| Morphology boundaries | deterministic, no labels | `tokenizer/morphology.py`, `tokenizer/punarchi.py` |

The alphabet we need is the one we already validated against 81.75M corpus aksharas. That
is what makes "no tokenizer" a real option rather than an aspiration.

## Architecture

```
text ──▶ segment (common.scripts)        ← ours, 0.0% split, NFC, lossless
      ──▶ akshara ids [B, N_blocks, ≤8]
      ──▶ deterministic method features (punarchi / morphology, no labels)
                 │
      ┌──────────┴───────────┐
      │ Level A: akshara emb │  + attention over the block's slots (block-local)
      │ Level B: 3 tables    │  word-start · final letter class · suffix id
      └──────────┬───────────┘
                 ▼  gated sum (zero-init → starts as the plain baseline)
      trunk at block granularity (same number of steps as a subword model)
                 ▼
      heads: next akshara (tied to the alphabet) · block length (1..8) · boundary aux
```

- **Level A** (`model/fusion.py:LevelA`): an akshara embedding of 419 rows, a slot
  positional embedding (≤8), and one attention layer *inside* the block, pooled to a single
  block vector. Block-local attention means a block is a syllable group: it cannot see the
  next block, so the front end is causal for free.
- **Level B**: three tiny embedding tables from the classical grammar — does this block
  start a word, what class does its last akshara have (uyir / mei / uyirmei / āytam /
  other), and does it *complete* a known case/number ending (30 suffixes from
  `morphology.SUFFIXES`). All three are computed by rules we wrote, not annotated data.
- **Gates are zero-initialised**, so the fused model at step 0 is *exactly* the plain
  model. Every ablation is "fuse this stream in", never "a different initialisation".
- **Heads**: next-akshara prediction is tied to the alphabet (no separate output matrix);
  a block-length classifier (9 classes) tells the decoder when a block ends. That is the
  multi-token-prediction shape: one trunk step, `k` aksharas emitted, so compute per Tamil
  character is set by the *learned* block length (mean 2.02 today, v4's 2.75 was the
  training signal) instead of by a frozen table.

## What it costs

| | Adhan Fusion | Swaram v4-32k | Qwen3-1.7B |
|---|---:|---:|---:|
| Vocabulary rows | **419** | 31,959 | 151,936 |
| Embedding params (`d=256`) | **0.107M** (107,264) | 8.18M | 38.90M |
| Tokens per akshara | block-length head (≈0.5) | 0.317 | 1.346 |
| Akshara fragmentation | impossible | 0.0% measured | 89.1% |

Trunk compute matches a subword model because the trunk runs per *block*. Sequence length
in blocks is the same as v4 tokens; the only extra work is the 419-row embedding lookup and
one attention layer over ≤8 slots (tiny, and it replaces the slot-level information a
subword token would have baked in).

## Training plan, cheapest first

1. **Build Fusion shards (CPU, no GPU).** For each document: akshara ids, block boundaries
   from a v4 tokenizer (`tokenize_spans`), method features. Deterministic, ~1–2 hours over
   the corpus. This is the only "tokenizer" step left, and it produces *targets*, not a
   vocabulary.
2. **CPU smoke: 15M params, 10M aksharas** — overfit a batch, then measure bits/akshara
   against the `adhan-nano` Stage 1b number (1.820) on the same held-out slice. This decides
   whether the block head learns at all. Hours on this box, not days.
3. **Ablation: does Level B earn its keep?** Train the same tiny model with gates frozen at
   zero vs enabled for the same token budget; compare (a) bits/akshara, (b) boundary F1 on
   sandhi-joined words, (c) sandhi agreement. CPU-feasible at 15M.
4. **Ablation: block head vs fixed 2-akshara blocks.** The block head must beat a fixed-size
   block at equal compute, or the extra head is not paying for itself.
5. **Rent a T4 weekend for `adhan-fusion-tiny` (~40M)** only if steps 2–4 pass. The 26 Dec
   artifact is the *tokenizer-free* claim, not a 1.7B parameter count.
6. **Distil Sarvam-M into it** (inference-only teacher, 24 GB card overnight) — a Fusion
   model distilled from Sarvam-M is fully ours in vocabulary *and* behaviour, and it needs
   no Qwen3.

### Kill criteria
- Step 2: block head fails to beat 3.0 bits/akshara at 15M on 10M aksharas → the block
  formulation is wrong; fall back to fixed 2–3-akshara blocks (still no tokenizer).
- Step 3: Level B moves bits/akshara by <1% but boundary F1 by ≥10 points → keep it as an
  auxiliary head only, not an input.
- Step 4: fixed blocks win at equal compute → ship fixed blocks and delete the length head.
  That is still a tokenizer-free model; the claim survives.

## Honest risks

- **From-scratch data.** A 40M model wants O(1–3B) aksharas to be worth training. We have
  ~300M Tamil chars in `data/raw/expanded` plus Sangam and the Tanglish corpus; at 2.02
  aksharas/block that is ~150M blocks. A 1B-akshara target needs more corpus or more
  epochs — this is the real constraint, not the architecture.
- **Block prediction is harder than token classification**, which is why the length head and
  multi-akshara supervision exist. If it degrades sample efficiency, step 4 catches it.
- **No Qwen3 fallback by design.** If Fusion fails, the fallback is a *smaller* Fusion or
  the existing Stage 1b `adhan-nano`, not a foreign checkpoint.
- **Cross-script is not in v0.** The Dravidian matrix (`common/scripts.py`) makes the same
  alphabet work for Telugu/Kannada/Malayalam (~1.4k rows for four scripts) — one trunk, four
  languages. That is the v1 story and the moat Agaram and Qwen3 cannot copy without
  re-tokenizing from scratch.

## Where the code is

- `src/adhan_slm/model/fusion.py` — alphabet, `FusionConfig`, Level A/B, `FusionFrontend`,
  `block_targets()` (the v4 bridge), parameter report.
- `src/adhan_slm/model/fusion_tests.py` — 8 tests: closed alphabet, arithmetic claim,
  lossless block coverage, mask semantics (padding cannot leak), zero-gate equivalence,
  method-feature ranges, Rust/Python parity.
- `src/adhan_slm/tokenizer/fast_bpe.py` — gained `aksharas()` so both Swaram paths can feed
  the front end identically.
