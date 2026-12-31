# Swaram tokenizer audit (2027-01-01)

Audit of `main` at `5a6b372`. Docs only: no code is changed here. Paths are under `src/adhan_slm/`
unless they start with `docs/` or `scripts/`. Tamil strings are test inputs, not yet checked by a
native reviewer.

**Machine for all measurements:** AMD Ryzen 5 5600X (12 threads), Linux 7.0.0-56, Python 3.11.16,
`tokenizers` 0.23.1, `jax` 0.10.2 (CPU).

**Existing tests:** `python3 -m pytest -q src/adhan_slm/tokenizer/*_tests.py tests/test_tokenizer_*.py`
gives 211 passed, 1 skipped. None of the findings below is caught by them.

No finding is rated **block**: nothing here executes untrusted data or crashes on ordinary text.

## Findings

### H1. The Rust path does not NFC-normalise; the Python path does (high)
- **Where:** `tokenizer/fast_bpe.py:365` (normaliser only replaces the space); `tokenizer/swaram_tokenizer.py:230` normalises.
- **Wrong:** decomposed ொ ோ ௌ give different IDs on the two paths. `inference.py:28` loads the Python tokenizer, while `scripts/freeze_fast_tokenizer.py` packs training data with the Rust one, so the same text can reach the model as different IDs.
- **Evidence:** repro `nfd`: Python `[39]`, Rust `[36, 631]`. Composed forms agree.
- **Fix:** prepend `normalizers.NFC()` in `AksharaBPE._build` (or normalise in `encode` and `encode_batch`), and decide one policy for both.

### H2. Python and Rust disagree when a cluster is not in the vocabulary (high)
- **Where:** `tokenizer/swaram_tokenizer.py:291` (the whole cluster becomes bytes); `tokenizer/fast_bpe.py:319-376` (Rust composes it from known codepoints).
- **Wrong:** ZWJ/ZWNJ clusters, and malformed clusters such as a vowel sign followed by pulli, get different IDs.
- **Evidence:** repro `zwj`: Python 10 IDs, Rust 5. On 379 Tamil lines from repo test data, with one vocab shared by both paths, 3 lines differ (two ZWJ/ZWNJ, one sign + pulli). `docs/reports/swaram_v4_tokenizer_2026-11-09.md:88` records one such case.
- **Fix:** in Python, fall back to per-codepoint vocab tokens before bytes, matching Rust. Add a parity test with these inputs.

### H3. A literal `▁` (U+2581) is decoded as a space (high)
- **Where:** `tokenizer/swaram_tokenizer.py:329`, `tokenizer/fast_bpe.py` `decode` (same `replace`).
- **Wrong:** the word mark is not escaped, so `decode(encode("a▁b"))` returns `"a b"` with no signal. SentencePiece-style dumps contain this character.
- **Evidence:** repro `word-mark`: `roundtrip False` on all three tokenizers.
- **Fix:** encode an input `▁` through byte fallback so it never maps to the word-mark ID.

### M1. NFD input does not round-trip byte for byte (medium)
- **Where:** `tokenizer/swaram_tokenizer.py:230`, `common/scripts.py` `segment`.
- **Wrong:** Python `decode(encode(x))` equals `NFC(x)`, not `x`. This also rewrites compatibility characters (for example U+212B, U+2126).
- **Evidence:** repro `nfd`: Python `roundtrip False`, Rust `True`.
- **Fix:** document "lossless up to NFC" and make H1 follow the same rule.

### M2. The default Python tokenizer is lossy (medium)
- **Where:** `tokenizer/swaram_tokenizer.py` `train(..., byte_fallback=False)`.
- **Wrong:** without byte fallback, newlines, tabs, Latin, emoji, ZWJ clusters and unseen Tamil numerals or symbols (௰ ௱ ௲ ௐ ௳-௺ are not in the inventory) become `<unk>`.
- **Evidence:** repro `digits-nobyte`, `zwj`, `orphan-sign` on `nobyte`: `roundtrip False`.
- **Fix:** default `byte_fallback=True`, as `scripts/freeze_fast_tokenizer.py` already does.

### M3. Lone surrogates raise different errors, or pass silently (medium)
- **Where:** `tokenizer/swaram_tokenizer.py:291` (`p.encode("utf-8")`), `tokenizer/fast_bpe.py:144`.
- **Wrong:** with byte fallback Python raises `UnicodeEncodeError` and Rust raises `TypeError`; without it Python returns `<unk>`.
- **Evidence:** repro `surrogate`.
- **Fix:** one documented rule (replace with U+FFFD, or raise `ValueError`) in both `encode` methods.

### M4. `merges.txt` cannot hold whitespace inside a merge (medium)
- **Where:** `tokenizer/swaram_tokenizer.py:396` (tab and newline separators, no escaping), `:404` (`strip()` and `splitlines()`).
- **Wrong:** a merge containing a newline, tab, U+2028 or a trailing space is dropped or split on reload, which re-ranks later merges. Training collapses whitespace, so only hand-built or older tables are exposed.
- **Evidence:** repro `merges reload False`.
- **Fix:** raise in `save` for such a merge.

### M5. JAX truncation drops `<eos>` (medium)
- **Where:** `tokenizer/jax_encode.py:37`.
- **Wrong:** `max_len` slices the ID list after `<eos>` was appended.
- **Evidence:** repro `jax max_len=3` returns `[[1, 606, 627]]`; `<eos>` is 2.
- **Fix:** truncate the body, then append `<eos>`.

### M6. Python encoding is quadratic in word length (medium)
- **Where:** `tokenizer/swaram_tokenizer.py:217` (rescans and splices after every merge).
- **Wrong:** a long run without spaces (URLs, base64, newline-joined text) stalls the encoder. Newlines and tabs do not end a word.
- **Evidence:** one word of 2k / 4k / 8k / 16k aksharas: 0.14 / 0.55 / 2.24 / 8.81 s. Rust: 0.016 s at 16k.
- **Fix:** keep the candidate pairs in a heap over a linked list, or cap the word length.

### L1. `AksharaBPE.train` drops tokens on every run (low)
- **Where:** `tokenizer/fast_bpe.py:248-256`.
- **Wrong:** single-codepoint aksharas exist both as PUA symbols and in the raw alphabet, so they collide on translation back. IDs are reassigned densely, so the only effect seen is a smaller vocab than requested.
- **Evidence:** `dropped 46 colliding tokens while leaving PUA space`.
- **Fix:** leave single-codepoint aksharas out of the PUA map.

### L2. Vocab files are not validated on load (low)
- **Where:** `tokenizer/swaram_tokenizer.py:400-409`.
- **Wrong:** duplicate or sparse IDs, a missing `<unk>` and malformed merge lines are accepted silently. Unknown IDs decode to `<unk>`.
- **Evidence:** code read.
- **Fix:** check IDs are dense and unique and the five specials are present.

## Coverage of the requested cases

| Case | Python (byte fallback) | Rust |
|---|---|---|
| NFC, pulli, uyirmei, aytham, Grantha (ஜ ஷ ஸ ஹ க்ஷ ஸ்ரீ) | exact | exact, same IDs |
| Two-part vowel signs, decomposed | NFC only (M1) | exact, other IDs (H1) |
| ZWJ / ZWNJ | exact | exact, other IDs (H2) |
| Tamil numerals and symbols, mixed script, emoji | exact | exact, same IDs |
| Empty, whitespace runs, CRLF, NBSP, NUL | exact | exact, same IDs |
| Literal `▁` | lossy (H3) | lossy (H3) |
| Lone surrogate | error (M3) | error (M3) |

Grantha: க்ஷ is two aksharas (க் + ஷ), because Tamil pulli does not join. This is intended (`common/scripts.py`, `join_conjuncts=False`).

**Fuzz:** 3,000 random strings over the Tamil block, whitespace, ASCII, ZWJ/ZWNJ, emoji and a combining accent (`▁` excluded): 0 round-trip failures on either path (Python compared with NFC).

**Determinism:** training and encoding on `tests/data/kural_clean.json` + `README.md` under `PYTHONHASHSEED=1` and `2` gave identical vocab, merge and ID hashes on each path (Python `dae09557d7be`/`f46410508942`, Rust `71e24af433c3`/`56c1dbd0eeb4`). The paths are not byte-compatible with each other on all input (H1, H2). `encode_batch_jax` returns the Python IDs.

**Special tokens and vocab format:** `vocab.json` is a `{token: id}` map, `merges.txt` is one `a<TAB>b` per line in rank order, and Rust also writes `tokenizer.json`. `<pad> <bos> <eos> <unk> <mask>` are IDs 0-4 from training, then `▁`, the 322-entry inventory and the optional 256 byte tokens. A search for `pickle`, `eval(`, `exec(` and `yaml.load` in the tokenizer and `eval/tokenizer_bench.py` found nothing; loading is JSON and text only.

## Performance

Same input for all three: 379 Tamil lines from repo test data repeated 20 times (2,727,740 characters), median of 3 runs, one vocab (4,000 tokens, 3,323 merges, byte fallback).

| Path | Time | Throughput |
|---|---:|---:|
| Python `SwaramTokenizer.encode` | 3.67 s | 743 kchar/s |
| Rust `AksharaBPE.encode` | 0.74 s | 3,693 kchar/s |
| `encode_batch_jax` (Python encode, then padding) | 8.71 s | 313 kchar/s |

The repeated input favours nothing on the Python path (it has no cache). These numbers do not compare with the docs' numbers, which used other vocabularies and documents.

## Docs versus code

"Backed" means a committed result file or a script whose inputs are in the repo. Nothing under `data/` is committed, so no frozen tokenizer can be rebuilt from a fresh clone.

| Claim | Where | Status |
|---|---|---|
| Inventory has 404 entries | `docs/tokenizer/WHITEPAPER_SWARAM.md:116,388` | **Wrong**: `len(default_akshara_inventory())` is 322 |
| Base vocabulary 216 uyirmei, about 250 | `docs/architecture/ARCHITECTURE_SWARAM_SLM.md:22,54` | **Stale**: code builds 23 × 12 = 276, 322 in all |
| Docstring says 247 base aksharas | `tokenizer/swaram_tokenizer.py:354` | **Stale** (322) |
| 1 token per akshara at base layer; multilingual BPE 3-6 | `ARCHITECTURE_SWARAM_SLM.md:37` | Unbacked range; the first part holds only for inventory clusters |
| Both layers lossless | whitepaper §3, architecture §2 | **Overstated**: M1, M2, H3 |
| Fertility 0.506, 178 vs 42 words, 2.5 Mchar/s, tax 4.21 / 1.21 / 3.26 / 8.56 | whitepaper abstract and §5.1; `TOKEN_TAX_BENCHMARK_V3.md` | Unbacked: `scripts/benchmark_token_tax.py` exists; corpus, artifacts and raw results are not committed |
| 1.00x tax | same | By definition (Swaram is the reference) |
| v1/v2 and v2/v3 tables (fertility, lossless, morphology 5.6% to 37.5%, throughput) | `TOKENIZER_BENCHMARK_V2.md`, `V3.md`, whitepaper §5.2 | Unbacked: script exists; inputs and raw results are not committed |
| 172 s freeze, 129 s pack, 258,338,989 tokens, loss 9.02 to 6.69 | whitepaper §5.3, §5.4, appendix C | Unbacked: no datasheet or log committed |
| Corpus 538,562 docs, 901.6M characters | whitepaper §4.1 | Unbacked here (also stated in `docs/corpus/CORPUS_EXPANSION_V2.md`; data not committed) |
| v4 comparison tables, 42,611 aksharas, 0.0% splits | `docs/reports/swaram_v4_tokenizer_2026-11-09.md` | Backed by `docs/reports/tokenizer_bench_results.json`; rebuilding needs local data |
| Intermediate steps 0.580 / 0.546 / 0.507 / 0.307, parity 101 to 1 of 1,500 | same report | Unbacked |
| "Tax" against a Tamil-trained BPE is planned | whitepaper §7.5 | **Stale**: `docs/reports/ab_swaram_vs_bpe.md` ran it and BPE won (0.346 vs 0.527) |
| Parity covered by tests | whitepaper §7.4 | Partly: H1 and H2 are not covered |

## Repro

Save as `repro.py` outside the source tree and run `PYTHONPATH=src python3 repro.py` from the repo root.

```python
from adhan_slm.tokenizer.swaram_tokenizer import SwaramTokenizer, default_akshara_inventory
from adhan_slm.tokenizer.fast_bpe import AksharaBPE
from adhan_slm.tokenizer.jax_encode import encode_batch_jax
import tempfile, time

C = ["தமிழ் மொழி மிகவும் தொன்மையானது.", "சங்க இலக்கியம் நமது பெருமை.",
     "படித்துக்கொண்டிருந்தேன் படித்தேன் படித்து"] * 3
py = SwaramTokenizer.train(C, vocab_size=1200, byte_fallback=True)
nb = SwaramTokenizer.train(C, vocab_size=600)
rs = AksharaBPE.from_python(py, default_akshara_inventory())
for name, s in [("nfd", "க\u0bc6\u0bbe"), ("zwj", "க்\u200dஷ"), ("orphan-sign", "\u0bbe"),
                ("word-mark", "a▁b"), ("digits-nobyte", "௧௨ ok")]:
    for label, t in (("py", py), ("nobyte", nb), ("rust", rs)):
        ids = t.encode(s)
        print(name, label, "ids", ids, "roundtrip", t.decode(ids) == s)
for label, t in (("py", py), ("rust", rs)):
    try:
        t.encode("\ud800")
    except Exception as e:
        print("surrogate", label, type(e).__name__)
print("jax max_len=3", encode_batch_jax(py, ["தமிழ் மொழி"], max_len=3)[0].tolist(),
      "eos", py.vocab["<eos>"])
d = tempfile.mkdtemp()
t = SwaramTokenizer(vocab={"a": 0}, merges=[("a", "\n")])
t.save(d + "/v", d + "/m")
print("merges reload", SwaramTokenizer.from_files(d + "/v", d + "/m").merges == t.merges)
for n in (4000, 16000):
    s = "படித்து" * (n // 4)
    a = time.perf_counter()
    py.encode(s)
    print("long", n, round(time.perf_counter() - a, 2), "s")
```
