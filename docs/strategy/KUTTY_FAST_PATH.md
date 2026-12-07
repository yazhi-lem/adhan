# Kutty v1: the fast path to a minimal sovereign Tamil model

> **Superseded 2026-11-09.** The Kutty track (Qwen3-1.7B fine-tune) is dropped in favour
> of [Adhan Fusion](ADHAN_FUSION.md): the vocabulary is the Tamil alphabet and merges are
> learned inside the model, so there is no foreign checkpoint and no tokenizer artifact.
> The measurements below (4.16x token reduction, embedding cost, free-GPU options) still
> hold and are reused there.

**2026-11-09.** The blocker in `factory/CURRENT.md` is not ideas, it is compute: no GPU on
`yazhi-one`, K1–K3 all need one. This note collects the levers that make the 26 Dec target
survivable *without* a GPU cluster, ordered by measured effect per hour spent. Every number
marked **[measured]** is from this repository today; **[estimate]** is a stated guess.

## 1. The biggest lever is already built: the tokenizer

Swaram v4 makes the same Tamil cost **4.16× fewer tokens** than Qwen3's tokenizer.
**[measured]** on `data/final/sft_v0_sangam/train.jsonl` (9,961 examples):

| | tokens | tok/akshara | aksharas per 4,096-token window |
|---|---:|---:|---:|
| Qwen3 tokenizer | 6,946,940 | 2.066 | 1,983 |
| swaram v4-32k | 1,668,398 | 0.496 | 8,256 |

Consequences, all of them free once we retokenize:

- **SFT v0 is 51 steps per epoch** at batch 8 × 4096 (`v4`), not 212. A single T4 epoch is
  minutes, not hours. `factory/NEXT.md` K2 assumes a GPU window; it needs a coffee break.
- **4.16× more Tamil per training hour**, and 4.16× more usable context on the phone.
- **245.7M fewer parameters**: Qwen3's embedding is `151,936 × 2048 = 311.2M` (tied);
  v4-32k is `31,959 × 2048 = 65.5M`. That is 14.5% of the model gone before any pruning,
  and it is the memory that hurts a phone.

This is the only lever with a measured multiplier. Everything below is smaller or riskier.

## 2. Embedding surgery — the "fusion" that actually pays

Swapping the tokenizer of a trained model is usually rejected because the embedding matrix
and the (tied) LM head are meaningless under the new vocabulary. There is a cheap warm
start: **initialise each new akshara token as the frequency-weighted mean of the Qwen3
sub-token embeddings it decomposes into**, then continue pretraining on a small Tamil mix.

- Recipe: for every v4 token `a`, tokenize `a` with the Qwen3 tokenizer → ids `i…j`;
  `E_new[a] = mean(E_qwen[i…j])`. Same for the tied output matrix.
- Why it can work: token embeddings are roughly compositional, and aksharas are
  syllables — a *coarser* unit than BPE pieces, so the mean is not a wild guess.
- Cost: ~3.5 GB of safetensors to read, no GPU; the matrix is 65M rows × 2048.
- Risk: the model's likelihoods are wrong at step 0 and need recovery. **[estimate]** a few
  hundred million Tamil tokens of continued pretraining (a T4 weekend) to get back to the
  same bits/akshara; on our tokenizer that is 4× more text per GPU-hour than Qwen3's ids.

If this works, "Kutty" stops being *Qwen3 with a fine-tune* and becomes *a Tamil model whose
tokenizer, vocabulary and embeddings are ours* — the sovereignty story without a 2B-token
pretrain.

## 3. Distillation is unblocked by inference, not by VRAM

`factory/CURRENT.md` B5 says Sarvam-M needs ≥48 GB. That is only true for *training* it.
Distillation only needs **teacher inference**: Sarvam-M 24B at Q4 is ~13–14 GB, which fits a
24 GB card, and even a sequence-level-only KD (sample outputs, filter, SFT on them) needs no
logits and no gradients for the teacher. **[estimate]** ~5–8k filtered examples from an
overnight 24 GB run.

Consequence: K3 stops waiting for an A100/H100 and becomes "one night on a 24 GB card",
which is the cheapest class of rental.

## 4. Free and near-free compute that is actually enough

The K2/K3 shape above is hours, not weeks:

| Option | What it gives | Fits |
|---|---|---|
| Kaggle notebooks | 2×T4 (16 GB each), ~30 h/week, free | QLoRA SFT of 1.7B on 4k ctx |
| Colab Pro | T4 / L4 / A100 (hour-limited) | K1 bake-off, Aram eval |
| Modal / Lambda spot | A10/L4 by the minute | teacher night for K3 |
| CPU (this box) | 1.7B Q4 GGUF inference, ~2–5 tok/s **[estimate]** | the *eval loop*: Aram, tamil-bench, prompt reads |

The last row matters more than it looks: with Q4 GGUF on CPU, the eval harness runs before,
during and after the GPU window, so no GPU hour is spent discovering that a checkpoint is bad.

## 5. Smaller, cheaper, still ours

- **Layer pruning.** Qwen3-1.7B has 28 layers. Dropping the most redundant 6–8 (ranked by
  cosine similarity of adjacent blocks, the ShortGPT/LLM-Pruner trick) gives ~1.2–1.3B and a
  ~25% faster phone decode; recovery is a short continued-pretrain, and the tokenizer makes
  it 4× cheaper. **[estimate]**
- **Speculative decoding.** Once a draft model shares the v4 tokenizer, a 30M-adhan draft
  can propose tokens for the 1.3B verifier for a 2–3× decode speedup with *identical*
  output (speculative decoding is lossless). **[estimate]** The current `adhan-nano` uses the
  old vocab; the draft must be retrained on v4 ids — that is a CPU-feasible job at 30M params.
- **RAG-first product scope.** Kutty v1's job is citing and explaining Sangam verses. A
  retriever over the 2,552-verse corpus plus a 400M model that is good at *reading the
  retrieved verse* beats a 1.7B that memorised nothing — and removes the "parametric
  knowledge" requirement from training. The citation bar (≥95%) is a retrieval problem, not
  a model-size problem.

## 6. What model fusion cannot do

Merging is **averaging, not learning**. TIES/DARE/SLERP/model-soup combine weights that
already contain a capability; if neither parent has Tamil, the child does not either.

Where fusion is real and cheap:

- **LoRA merge** — train adapters, fold them into the base (free, exact).
- **Task arithmetic** — `SFT_checkpoint − base + base_Tamil` style edits, for steering, not
  for adding a language.
- **Multi-mix souping** — average SFT checkpoints from different data mixes to reduce
  variance; same base model required.
- **Embedding transplant (§2)** — the one fusion that changes what the model can *see*.

Use it as regularisation and warm-start, never as a substitute for tokens.

## 7. Sovereignty ladder (what "ours" can mean)

| Rung | Artifact | Licence | Sovereignty gap |
|---|---|---|---|
| 0 | Qwen3-1.7B fine-tune (today's plan) | Apache-2.0 weights, ours to relicense | weights trained by Alibaba; no Tamil tokenizer |
| 1 | + v4 tokenizer & embeddings (§2) | Apache-2.0 + ours | tokenizer/vocab/embeddings are ours; trunk still theirs |
| 2 | + layer-pruned, distilled from Sarvam-M (§3–5) | Apache-2.0 | same trunk, fewer layers |
| 3 | From-scratch `adhan-mini` (~100M) distilled from Sarvam-M | ours | needs ~10B tokens and a rented GPU week |

Rungs 1–2 are reachable by 26 Dec. Rung 3 is a Q1 2027 line item, and it is the only rung
where "sovereign" means every weight was trained here.

## 8. Ordered plan, cheapest first

1. **Retokenize SFT v0 and the shards to v4-32k** — days of CPU, zero GPU. Kills the
   "old vocab" debt before any GPU hour is spent. (Blocks everything else.)
2. **Embedding transplant prototype** (§2) — CPU, no GPU: read the base weights, build the
   new matrix, run a few hundred CPU steps on the retrieval SFT set, measure bits/akshara.
   If the warm start is near a random init, abandon the idea before renting anything.
3. **K2 on a free T4** — 51 steps/epoch is a coffee break; run 2–3 epochs with the
   no-SFT regression gate.
4. **K3 teacher night on a 24 GB card** (§3), then filter and fold into SFT v1.
5. **Layer prune + short recovery** (§5) only if phone decode is the binding constraint.
6. **RAG + citation eval first** (§5); it decides whether the 1.7B (or the 1.2B) is even the
   right product artifact.

Steps 1–2 need no GPU and no permission. They are the answer to "build it fast": the model
we ship is decided by the tokenizer we already beat Agaram with, and the only thing standing
between here and a phone demo is a retokenize plus a T4 afternoon.
