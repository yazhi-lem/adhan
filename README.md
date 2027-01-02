# Adhan

Tamil-first SLM: data, tokenization, training and evaluation.

Current state and the docs map live in [`docs/README.md`](./docs/README.md). Retired plans are summarised in [`archives/`](./archives); the old `factory/` status files were removed on 2026-11-21.

Adhan's current direction is the **Yazhi (`yzh`) harness** and **data collection for the pure-Tamil model and voice model**.

**Yazhi harness.** Adhan is the harness's worker (`HARNESS_WORKER=adhan`); the `yzh` harness lives in `yazhi-api` and voice stages run inside it. See [`docs/voice/INDIC_VOICE_PLAN.md`](docs/voice/INDIC_VOICE_PLAN.md), [`docs/strategy/ADHAN_FUSION.md`](docs/strategy/ADHAN_FUSION.md) and [`docs/strategy/PURE_AND_FAST_E2E.md`](docs/strategy/PURE_AND_FAST_E2E.md). The earlier **Kutty** Qwen3-1.7B fine-tune plan was superseded on 9 Nov 2026 ([`docs/strategy/KUTTY_FAST_PATH.md`](docs/strategy/KUTTY_FAST_PATH.md) is historical, not current work).

**Pure-Tamil model and voice data.** Swaram and `adhan-nano` remain the measured research track where the akshara (உயிர்–மெய் / *swaram*) is the atomic token and modelling is agglutination-aware; training is JAX/Flax with MLflow tracking. `adhan-nano` is 14.5M params at 1.820 bits/akshara and its generations are not yet coherent Tamil. Data collection for the pure-Tamil model and voice model follows the licence/consent and F0–F5 gates in [`docs/voice/FOUNDATIONS.md`](docs/voice/FOUNDATIONS.md) before any training run.

The research track is real and measured, but read it honestly. English-centric GPT-4
tokenization spends **4.21×** the tokens on the same Tamil text
([`docs/tokenizer/TOKEN_TAX_BENCHMARK_V3.md`](docs/tokenizer/TOKEN_TAX_BENCHMARK_V3.md),
[`docs/tokenizer/WHITEPAPER_SWARAM.md`](docs/tokenizer/WHITEPAPER_SWARAM.md)) — that is the
token tax. The claim that Swaram *solves* it did not survive its first controlled test: a
Tamil-trained SentencePiece BPE is 1.52× more compressed than Swaram (0.346 vs 0.527
tok/akshara), and Swaram's 0.527 is essentially tied with Sarvam-1's 0.538
([`docs/reports/ab_swaram_vs_bpe.md`](docs/reports/ab_swaram_vs_bpe.md)).

- **Status and doc map:** [`docs/README.md`](docs/README.md) · **Capabilities and ship bars:** [`docs/behaviour/CAPABILITIES.md`](docs/behaviour/CAPABILITIES.md)
- **Architecture:** [`docs/architecture/ARCHITECTURE_SWARAM_SLM.md`](docs/architecture/ARCHITECTURE_SWARAM_SLM.md) · **Commands:** [`docs/DEV.md`](docs/DEV.md)
- **No GPU required:** [`docs/training/CPU_TRAINING.md`](docs/training/CPU_TRAINING.md) · free T4: [`docs/training/COLAB_T4.md`](docs/training/COLAB_T4.md)
- **Languages:** [`lang/README.md`](lang/README.md) (Tamil flagship, English bridge, Dravidian and Indo-Aryan next)

[Contributor setup and checks](CONTRIBUTING.md)

## Install

```bash
git clone https://github.com/yazhi-lem/adhan.git && cd adhan
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,jax,tamil-nlp]"          # CPU JAX wheels: works anywhere
pip install -e ".[dev,jax-cuda,tamil-nlp]"     # or: NVIDIA GPU (CUDA 12, Linux)
pip install -e ".[serving]"                    # for `adhan serve`
pip install -e ".[torch]"                      # optional PyTorch trainer (scripts/train_efficient.py)
```

## The `adhan` CLI

```bash
adhan start --mlflow                              # environment + MLflow UI (http://localhost:5000)
adhan status                                      # data, tokenizer and checkpoint readiness
adhan train --overfit-batch                       # 1-minute wiring gate before any long run
adhan train --model nano --device cpu --trace     # train with live tracing
adhan serve --port 8000 --model adhan-nano        # REST/streaming API; 503 until a checkpoint is loaded
adhan eval                                        # Thirukkural, sandhi, morphology, kid prompts
adhan interact                                    # terminal session with live tokenization
adhan mutate quantize --checkpoint checkpoints/adhan-nano --format int8   # see factory: export rework
```

Logs rotate under `logs/adhan_cli_*.log` (symlink: `logs/adhan_cli_latest.log`). `--trace` adds per-step timing,
fertility and JAX memory profiling.

## Evaluation

`src/adhan_slm/eval/`: the Thirukkural harness (1,330 couplets), morphology + sandhi probes (புணர்ச்சி, per
Tholkāppiyam), 50 kid-level prompts, the classical unigram floor and model perplexity, all combined into one
`run_eval` JSON report ([`docs/behaviour/EVAL_TAMIL.md`](docs/behaviour/EVAL_TAMIL.md)). Safety: [`docs/behaviour/ARAM_HARNESS.md`](docs/behaviour/ARAM_HARNESS.md).
Serving: [`docs/serving/DEPLOYMENT.md`](docs/serving/DEPLOYMENT.md).
- **Tamil Tokenizer Benchmark (`src/adhan_slm/eval/tokenizer_bench.py`):** fertility, grapheme splits and cost per 1k sentences on a frozen eval corpus. Reproduce with `scripts/reproduce_benchmark.sh` — see [`docs/REPRODUCE_BENCHMARK.md`](docs/REPRODUCE_BENCHMARK.md).

---

## License

MIT
