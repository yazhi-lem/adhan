#!/usr/bin/env python3
"""Build Adhan Fusion training shards (akshara ids + block structure), no vocabulary.

    python scripts/build_fusion_shards.py \
        --corpus data/raw/expanded --chars 10000000 \
        --corpus data/raw/tanglish/tanglish_corpus.jsonl --chars 2000000 \
        --tokenizer data/final/swaram_v4e_32k_nano \
        --out data/final/fusion_shards_10m --seq-len 128

What a row means
----------------
Each row is ``seq_len`` *blocks*; a block is 1–8 aksharas plus three deterministic
method features. The model predicts block ``i+1`` from block ``i`` (see
``model.fusion_lm.shift_targets``), so a row of T blocks yields T-1 training
positions. Documents are separated by an EOS block, so packed rows never learn
across a document boundary that is not marked.

Why there is no vocabulary here
-------------------------------
Swaram v4 is used only to *derive* block boundaries (``tokenize_spans``). The ids
written to disk are akshara ids from the closed 417-entry alphabet. Changing the
merge table later re-derives the blocks and leaves every id meaning the same thing.

Outputs (all ``.npy``, memmap-friendly, so a GPU notebook can stream them):
    akshara_ids-<split>.npy   int16 [rows, seq_len, max_block]
    block_len-<split>.npy     int8  [rows, seq_len]        1..max_block
    word_start-<split>.npy    int8  [rows, seq_len]
    final_class-<split>.npy   int8  [rows, seq_len]
    suffix_id-<split>.npy     int8  [rows, seq_len]
    manifest.json             counts, sources, tokenizer hash, alphabet size
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adhan_slm.model.fusion import (  # noqa: E402
    EOS_AKSHARA,
    N_AKSHARA,
    N_SUFFIX,
    UNK_AKSHARA,
    block_targets,
)
from adhan_slm.tokenizer.fast_bpe import AksharaBPE  # noqa: E402

DEFAULT_TOKENIZER = "data/final/swaram_v4e_32k_nano"
DEFAULT_OUT = "data/final/fusion_shards"


def documents(path: Path) -> Iterator[str]:
    """Yield document text from a ``.jsonl`` file or a directory of them."""
    paths: Sequence[Path] = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for file in paths:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = record.get("text") if isinstance(record, dict) else record
                if isinstance(text, str) and text:
                    yield text


def is_val(doc: str, seed: int, val_frac: float) -> bool:
    """Deterministic split: hash the document, compare to a fixed threshold."""
    if val_frac <= 0:
        return False
    digest = hashlib.sha256(f"{seed}|{doc}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < val_frac


def pack(
    stream: List[Tuple[int, ...]], seq_len: int, pad_block: Tuple[int, ...]
) -> List[List[Tuple[int, ...]]]:
    """Chop a flat block stream into fixed-length rows, padding the last one."""
    rows = [stream[i : i + seq_len] for i in range(0, len(stream), seq_len)]
    if rows and len(rows[-1]) < seq_len:
        rows[-1] = rows[-1] + [pad_block] * (seq_len - len(rows[-1]))
    return rows


def build(
    corpora: List[Tuple[Path, int]],
    tokenizer: AksharaBPE,
    out: Path,
    seq_len: int,
    val_frac: float,
    seed: int,
    max_blocks: int,
) -> dict:
    max_block = 8
    eos_block = ((EOS_AKSHARA,) + (0,) * (max_block - 1), 1, 0, 4, 0)
    # Padding is a block of length 0, so the loss masks it instead of training on
    # repeated EOS: `shift_targets` keeps a position only when target_len > 0.
    pad_block = ((0,) * max_block, 0, 0, 4, 0)

    splits = {"train": [], "val": []}
    stats = {
        "chars": 0,
        "aksharas": 0,
        "documents": 0,
        "blocks": {"train": 0, "val": 0},
    }
    started = time.perf_counter()
    for path, budget in corpora:
        taken = 0
        for text in documents(path):
            if taken >= budget:
                break
            taken += len(text)
            stats["chars"] += len(text)
            stats["documents"] += 1
            targets = block_targets(tokenizer, text)
            stream: List[Tuple[Tuple[int, ...], int, int, int, int]] = []
            for ids, length, ws, fc, sf in zip(
                targets["akshara_ids"],
                targets["block_len"],
                targets["word_start"],
                targets["final_class"],
                targets["suffix_id"],
            ):
                stream.append((tuple(ids), length, ws, fc, sf))
            stats["aksharas"] += sum(s[1] for s in stream)
            stream.append(eos_block)
            split = "val" if is_val(text, seed, val_frac) else "train"
            if max_blocks and stats["blocks"][split] + len(stream) > max_blocks:
                stream = stream[: max(0, max_blocks - stats["blocks"][split])]
            stats["blocks"][split] += len(stream)
            splits[split].extend(stream)
            if max_blocks and stats["blocks"]["train"] >= max_blocks and split == "train":
                break
        print(
            f"  {path}: {taken:,} chars, totals {stats['chars']:,} chars / "
            f"{stats['blocks']['train']:,} train blocks in {time.perf_counter()-started:.0f}s"
        )

    out.mkdir(parents=True, exist_ok=True)
    for split, stream in splits.items():
        rows = pack(stream, seq_len, pad_block) if stream else []
        if not rows:
            continue
        n = len(rows)
        ids = np.zeros((n, seq_len, max_block), dtype=np.int16)
        block_len = np.zeros((n, seq_len), dtype=np.int8)
        word_start = np.zeros((n, seq_len), dtype=np.int8)
        final_class = np.zeros((n, seq_len), dtype=np.int8)
        suffix_id = np.zeros((n, seq_len), dtype=np.int8)
        for r, row in enumerate(rows):
            for c, block in enumerate(row):
                block_ids, length, ws, fc, sf = block
                ids[r, c, : len(block_ids)] = block_ids
                block_len[r, c] = max(1, length)
                word_start[r, c] = ws
                final_class[r, c] = fc
                suffix_id[r, c] = sf
        np.save(out / f"akshara_ids-{split}.npy", ids)
        np.save(out / f"block_len-{split}.npy", block_len)
        np.save(out / f"word_start-{split}.npy", word_start)
        np.save(out / f"final_class-{split}.npy", final_class)
        np.save(out / f"suffix_id-{split}.npy", suffix_id)
        print(
            f"  {split}: {n:,} rows x {seq_len} blocks x {max_block} slots "
            f"({ids.nbytes / 1e6:.1f} MB ids)"
        )

    manifest = {
        "format": "adhan-fusion-shards/1",
        "seq_len": seq_len,
        "max_block": max_block,
        "n_akshara": N_AKSHARA,
        "n_suffix": N_SUFFIX,
        "unk_akshara": UNK_AKSHARA,
        "eos_akshara": EOS_AKSHARA,
        "val_frac": val_frac,
        "seed": seed,
        "corpora": [
            {
                "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                "chars_budget": None if b >= 10**12 else b,
            }
            for p, b in corpora
        ],
        "tokenizer": str(path_of_tokenizer),
        "tokenizer_vocab_sha256": hashlib.sha256(
            (Path(path_of_tokenizer) / "vocab.json").read_bytes()
        ).hexdigest()[:16],
        "stats": stats,
        "sampling": "documents in file order, split by sha256(seed|doc); EOS block per document",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"manifest: {out / 'manifest.json'}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", action="append", required=True, help="*.jsonl file or dir")
    ap.add_argument("--chars", action="append", type=int, help="char budget per --corpus")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Swaram dir (block source)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seq-len", type=int, default=128, help="blocks per row")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-blocks", type=int, default=0, help="stop after N blocks (0 = no cap)")
    args = ap.parse_args()

    global path_of_tokenizer
    path_of_tokenizer = Path(args.tokenizer)
    if not path_of_tokenizer.is_absolute():
        path_of_tokenizer = ROOT / path_of_tokenizer
    if not (path_of_tokenizer / "vocab.json").exists():
        print(f"ERROR: no tokenizer at {path_of_tokenizer}", file=sys.stderr)
        return 2

    budgets = list(args.chars or [])
    corpora: List[Tuple[Path, int]] = []
    for i, spec in enumerate(args.corpus):
        path = Path(spec) if Path(spec).is_absolute() else ROOT / spec
        if not path.exists():
            print(f"ERROR: corpus not found: {path}", file=sys.stderr)
            return 2
        corpora.append((path, budgets[i] if i < len(budgets) else 10**12))

    tokenizer = AksharaBPE.load(path_of_tokenizer)
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    build(corpora, tokenizer, out, args.seq_len, args.val_frac, args.seed, args.max_blocks)
    return 0


path_of_tokenizer: Path = ROOT / DEFAULT_TOKENIZER

if __name__ == "__main__":
    raise SystemExit(main())
