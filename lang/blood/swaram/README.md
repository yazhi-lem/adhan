# Swaram in Blood (lab port)

A port of the inference path of `SwaramTokenizer`: load `vocab.json` + `merges.txt`, encode text
to IDs, decode IDs to text. **Python stays the production tokenizer and the reference.** Nothing
imports this folder, CI does not install Blood, and training stays in Python. Blood 0.0.28 is
pre-alpha; do not use this in production.

## Pin

| | |
|---|---|
| `blood --version` | `blood 0.0.28 (#de7e0ab5, store vintage #b6a0044a)` |
| Toolchain | `~/.blood/toolchains/v0.0.28` (Linux x86-64) |
| sha256 of the `blood` binary | `988ce52183d0709b86602a9cc49d8a83282b25a636c196c384806868568cba10` |
| C toolchain used | Ubuntu clang 21.1.8, through `BLOOD_CC` |

## Build and check

```bash
export BLOOD_OFFLINE=1            # no downloads
export BLOOD_CC=/path/to/clang    # only if clang (16+) is not on PATH
(cd lang/blood/swaram && ~/.blood/bin/blood test --frozen)
PYTHONPATH=src python3 lang/blood/swaram/parity.py --bench
```

`parity.py` builds the binary into a temporary directory and fails on any difference. No frozen
Swaram vocabulary is committed, so it trains small tables from repo text. To check a real
artifact (for example `data/final/swaram_v4_32k`), pass `--tokenizer-dir`.

Binary use: `swaram run|special|bench vocab.json merges.txt`, one request per stdin line. A JSON
string is encoded, a JSON array of IDs is decoded, and `special` adds `<bos>`/`<eos>`.

## Measured (2027-01-01, AMD Ryzen 5 5600X, Linux 7.0.0, Python 3.11.16)

Encode only, same process-internal timer boundary (tables and input already loaded), median of 5,
12,280 lines / 2,901,760 characters / 701,700 IDs, 4,000-token table with byte fallback:

| | time | throughput |
|---|---:|---:|
| Python `SwaramTokenizer.encode` | 3.842 s | 755 kchar/s |
| Blood | 1.595 s | 1,819 kchar/s |

This is one input and one small table. The Rust `AksharaBPE` path is faster than both in the
audit's separate measurement (different input).

## Blood gaps and differences

- **No NFC function.** `std.text` has `decompose`, `compose` and `combining_class` but
  `blood map --sig 'std.*nfc*'` answers `error: no match for 'std.*nfc*'`. NFC is written here.
- **No general-category query** (`std.*categor*`: no match). "Letter or mark" is built from
  `is_alphabetic` and `mark_kind` with the Nl/So ranges removed by hand.
- **`std.json.decode<str>` accepts a lone surrogate escape** and returns U+FFFD with no error.
  The port checks the request line and refuses it, as Python does with byte fallback.
- **Without byte fallback** Python maps a lone surrogate in a `str` to `<unk>`. A Blood `str`
  cannot hold one, so the port refuses the request.
- **Unicode versions differ:** Blood 18.0, Python 3.11 14.0. The codepoint sweep covers only
  characters assigned in Python's version.
- **Clang 16+ is required** for native builds and tests
  (`[lower] rejected emit: could not start clang`); it is not part of the toolchain.
- The port shares Python's behaviour on the audit's findings, including the literal `▁` loss and
  quadratic time on very long words. It follows the Python path, not the Rust one.
