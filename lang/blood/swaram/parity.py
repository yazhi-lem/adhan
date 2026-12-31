#!/usr/bin/env python3
"""Compare the Blood port with ``SwaramTokenizer`` on IDs and decoded text.

PYTHONPATH=src python3 lang/blood/swaram/parity.py [--bench] [--tokenizer-dir DIR]

Exits non-zero on any difference. Without ``--tokenizer-dir`` it trains small tables from repo
text into a temporary directory, because no frozen Swaram vocabulary is committed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from datetime import date
from pathlib import Path

from adhan_slm.tokenizer.fast_bpe import AksharaBPE
from adhan_slm.tokenizer.swaram_tokenizer import SwaramTokenizer, default_akshara_inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BLOOD = Path(os.environ.get("BLOOD", Path.home() / ".blood/bin/blood"))
TAMIL = re.compile("[\u0b80-\u0bff]")

# Audit items 1 (segmentation) and 5 (edge cases).
CASES = [
    "தமிழ்",
    "க்",
    "க கா கி கீ கு கூ கெ கே கை",
    "கொ கோ கௌ",
    "க\u0bc6\u0bbe க\u0bc7\u0bbe க\u0bc6\u0bd7 ஒ\u0bd7",  # decomposed
    "ஜ ஷ ஸ ஹ ஶ க்ஷ ஸ்ரீ ஶ்ரீ",
    "க்\u200dஷ க்\u200cஷ \u200dக a\u200d",
    "௦௧௨௩௪௫௬௭௮௯ ௰௱௲",
    "ௐ ௳௴௵௶௷௸௹௺",
    "எஃகு அஂ \u0bbe x\u0bbe 1\u0bbe \u0bc1\u0bcd",
    "Hello தமிழ் 123, ok?",
    "😀 👨\u200d👩\u200d👧 🇮🇳",
    "",
    " ",
    "a  \t\n\r\n  b\u00a0c\u2028d ",
    "a▁b",
    "<pad> <unk> <0x41>",
    "a\x00b",
    "\u212b \u2126 e\u0301 q\u0323\u0307 q\u0307\u0323 \uac00 \u1100\u1161",
    "\u2160\u0bbe \u24b6\u0bbe \u0915\u094d\u0937 \u0915\u1cd0",
    "படித்து" * 3000,
    "தமிழ் மொழி " * 5000,
]
# Lone surrogates are not valid UTF-8; both sides must refuse them.
SURROGATES = ["\ud800", "a\udfffb", "\udc00\ud800"]


def real_lines() -> list[str]:
    """Distinct Tamil lines from test data and eval samples committed to the repo."""
    out: list[str] = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        out += path.read_text(encoding="utf-8").splitlines()
    for kural in json.loads((ROOT / "tests/data/kural_clean.json").read_text(encoding="utf-8")):
        out += str(kural).splitlines()
    for path in sorted((ROOT / "docs/reports").glob("agaram_*_n50.jsonl")):
        for row in path.read_text(encoding="utf-8").splitlines():
            for value in json.loads(row).values():
                if isinstance(value, str):
                    out += value.splitlines()
    return list(dict.fromkeys(line for line in out if TAMIL.search(line)))


def codepoint_sweep() -> list[str]:
    """Every assigned codepoint, alone and before a vowel sign (checks NFC and clustering)."""
    out = []
    for cp in range(0x110000):
        if unicodedata.category(chr(cp)) not in ("Cn", "Cs", "Co"):
            out += [chr(cp), chr(cp) + "\u0bbe"]
    return out


def build(out: Path) -> Path:
    env = {**os.environ, "BLOOD_OFFLINE": "1"}
    subprocess.run([BLOOD, "build", "--frozen", "-o", out], cwd=HERE, env=env, check=True)
    return out


def blood(binary: Path, mode: str, tables: Path, requests: list) -> list[str]:
    payload = "".join(json.dumps(r) + "\n" for r in requests).encode()
    cmd = [binary, mode, tables / "vocab.json", tables / "merges.txt"]
    run = subprocess.run(cmd, input=payload, capture_output=True, check=True)
    return run.stdout.decode("utf-8").split("\n")[: len(requests)]


def expected(tok: SwaramTokenizer, text: str, special: bool) -> dict:
    try:
        ids = tok.encode(text, add_special=special)
    except UnicodeEncodeError:
        return {"error": "invalid input"}
    return {"ids": ids, "text": tok.decode(ids)}


def compare(binary: Path, name: str, tables: Path, texts: list[str], special: bool = False) -> int:
    """Return the number of differing requests."""
    tok = SwaramTokenizer.from_files(str(tables / "vocab.json"), str(tables / "merges.txt"))
    got = blood(binary, "special" if special else "run", tables, texts)
    bad = [t for t, g in zip(texts, got) if json.loads(g) != expected(tok, t, special)]
    bad += texts[len(got) :]
    print(f"{name}: {len(texts)} inputs, {len(texts) - len(bad)} matching")
    for text in bad[:5]:
        print("  differs:", ascii(text)[:120])
    return len(bad)


def bench(binary: Path, tables: Path, lines: list[str]) -> None:
    texts = lines * 20
    tok = SwaramTokenizer.from_files(str(tables / "vocab.json"), str(tables / "merges.txt"))
    py, bl, counts = [], [], set()
    for _ in range(5):
        start = time.perf_counter()
        counts.add(sum(len(tok.encode(t)) for t in texts))
        py.append(time.perf_counter() - start)
        nanos, n_ids = blood(binary, "bench", tables, texts)[0].split()
        counts.add(int(n_ids))
        bl.append(int(nanos) / 1e9)
    if len(counts) != 1:
        raise SystemExit(f"benchmark runs disagree on token count: {counts}")
    chars = sum(map(len, texts))
    print(f"bench {date.today()} {platform.machine()} Python {platform.python_version()}")
    print(
        f"  input: {len(texts)} lines, {chars} chars, {counts.pop()} ids; encode only, median of 5"
    )
    for name, runs in (("python", py), ("blood", bl)):
        sec = statistics.median(runs)
        print(f"  {name}: {sec:.3f} s, {chars / sec / 1000:.0f} kchar/s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer-dir", type=Path, help="existing vocab.json + merges.txt")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--no-sweep", action="store_true", help="skip the all-codepoints check")
    args = ap.parse_args()

    lines = real_lines()
    if len(lines) < 200:
        raise SystemExit(f"only {len(lines)} real lines found")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        binary = build(work / "swaram")
        if args.tokenizer_dir:
            tables = {"given": args.tokenizer_dir}
        else:
            tables = {name: work / name for name in ("bytes", "nobytes", "rust")}
            trained = SwaramTokenizer.train(lines, vocab_size=4000, byte_fallback=True)
            plain = SwaramTokenizer.train(lines, vocab_size=2000)
            for name, tok in (("bytes", trained), ("nobytes", plain)):
                tables[name].mkdir()
                tok.save(str(tables[name] / "vocab.json"), str(tables[name] / "merges.txt"))
            # The layout freeze_fast_tokenizer.py writes and inference.py loads.
            AksharaBPE.from_python(trained, default_akshara_inventory()).save(tables["rust"])

        bad = 0
        for name, path in tables.items():
            vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
            edge = CASES + default_akshara_inventory()
            # Without byte tokens Python maps a lone surrogate to <unk>; a Blood str cannot
            # hold one, so the port refuses it. That difference is listed in README.md.
            if "<0x00>" in vocab:
                edge += SURROGATES
            bad += compare(binary, f"{name}/cases", path, edge)
            bad += compare(binary, f"{name}/real lines", path, lines)
            bad += compare(binary, f"{name}/bos-eos", path, CASES, special=True)
            # Arbitrary IDs: unknown, negative, specials and broken UTF-8 byte runs.
            tok = SwaramTokenizer.from_files(str(path / "vocab.json"), str(path / "merges.txt"))
            top = max(vocab.values())
            seqs = [[-1, top + 1], list(range(8)), list(range(top - 270, top + 1))]
            seqs += [[vocab[f"<0x{b:02X}>"]] for b in (0x80, 0xE0, 0xFF) if "<0x00>" in vocab]
            got = [json.loads(g)["text"] for g in blood(binary, "run", path, seqs)]
            wrong = sum(g != tok.decode(s) for g, s in zip(got, seqs))
            print(f"{name}/id decode: {len(seqs)} inputs, {len(seqs) - wrong} matching")
            bad += wrong

        first = next(iter(tables.values()))
        if not args.no_sweep:
            bad += compare(binary, "codepoint sweep", first, codepoint_sweep())
        cmd = [binary, "run", first / "vocab.json", first / "merges.txt"]
        raw = subprocess.run(cmd, input=b'"\xff"\n', capture_output=True)
        print(f"invalid UTF-8 bytes on stdin: exit {raw.returncode} (non-zero expected)")
        bad += raw.returncode == 0
        if args.bench:
            bench(binary, first, lines)
    print("PARITY", "OK" if not bad else f"FAILED: {bad} differences")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
