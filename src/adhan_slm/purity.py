"""Purity gates (P1–P4) for an Adhan release artifact.

"Pure" is a product property, not a slogan: no foreign tokenizer in the product
path, no split aksharas, no unlicensed source, and no datasheet without dedup /
leak / PII counts. This module makes those checks runnable in CI.

    adhan-purity model checkpoints/adhan-fusion
    adhan-purity datasheet data/final/adhan-fusion/datasheet.json --strict
    adhan-purity segment data/eval/tamil_1k.txt
    python -m adhan_slm.purity all --model ... --datasheet ... --strict

Exit code is 0 only when every requested check passes. The checks are
deterministic and need no JAX, so they run on any CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

# --- P1: a product artifact directory must not carry a borrowed tokenizer -----
FOREIGN_TOKENIZER_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "spiece.model",
        "vocab.model",
        "merges.txt",  # Swaram's own artifact is allowed only via --allow-swaram-merges
    }
)

# --- P2: reserved/unassigned Tamil codepoints that must never be vocabulary ---
# U+0BC3..U+0BC5 and U+0BC9 are unassigned in the Tamil block; a table built
# from a naive range loop picks them up (148 junk rows shipped once already).
RESERVED_TAMIL = frozenset("\u0bc3\u0bc4\u0bc5\u0bc9")

# --- P4: a release datasheet must state these counts --------------------------
REQUIRED_RELEASE_FIELDS = (
    "documents",
    "duplicates_removed",
    "leaks_removed",
    "pii_removed",
    "benchmarks",
    "sources",
)
REQUIRED_SOURCE_FIELDS = ("name", "licence", "sha256")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass
class PurityReport:
    checks: List[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(name, ok, detail))

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "checks": [c.as_dict() for c in self.checks]}


# --------------------------------------------------------------------------- P1
def check_no_foreign_tokenizer(
    model_dir: str | Path, *, allow_swaram_merges: bool = False
) -> Check:
    """P1: fail if a borrowed HF/SentencePiece tokenizer sits in the artifact dir."""
    path = Path(model_dir)
    if not path.exists():
        return Check("no_foreign_tokenizer", False, f"not found: {path}")
    banned = set(FOREIGN_TOKENIZER_FILES)
    if allow_swaram_merges:
        banned.discard("merges.txt")
    found = sorted(p.name for p in path.rglob("*") if p.name in banned)
    if found:
        return Check("no_foreign_tokenizer", False, f"foreign tokenizer files: {found}")
    return Check("no_foreign_tokenizer", True, "no foreign tokenizer files")


# --------------------------------------------------------------------------- P2
def check_alphabet() -> Check:
    """P2a: the closed alphabet is 417 symbols behind 419 embedding rows."""
    from adhan_slm.model.fusion import AKSHARAS, N_AKSHARA

    if len(AKSHARAS) != 417 or N_AKSHARA != 419:
        return Check(
            "alphabet_closed",
            False,
            f"alphabet={len(AKSHARAS)} rows={N_AKSHARA}, expected 417/419",
        )
    if N_AKSHARA * 256 != 107_264:
        return Check("alphabet_closed", False, "embedding arithmetic is not 419*256=107,264")
    return Check("alphabet_closed", True, "417 symbols / 419 rows / 107,264 params at d=256")


def _only_tamil(text: str) -> bool:
    return bool(text) and all("\u0b80" <= ch <= "\u0bff" for ch in text)


def check_segmentation(samples: Iterable[str]) -> Check:
    """P2b: no akshara may be split, and well-formed Tamil must produce no unk."""
    from adhan_slm.common.scripts import TAMIL, segment
    from adhan_slm.model.fusion import AKSHARAS

    alphabet = set(AKSHARAS)
    split: List[str] = []
    unknown: List[str] = []
    for text in samples:
        for akshara in segment(text, (TAMIL,)):
            if segment(akshara, (TAMIL,)) != [akshara]:
                split.append(akshara)
            # A Tamil-block unit outside the closed alphabet is the real failure;
            # a foreign symbol going to unk is expected and is not this gate.
            if akshara not in alphabet and _only_tamil(akshara):
                unknown.append(akshara)
    if split:
        return Check("segmentation_lossless", False, f"split aksharas: {split[:10]}")
    if unknown:
        return Check(
            "segmentation_lossless", False, f"Tamil units outside the alphabet: {unknown[:10]}"
        )
    return Check("segmentation_lossless", True, "0 split aksharas, 0 unk on the sample")


def check_vocab_file(vocab_json: str | Path) -> Check:
    """P2c: a frozen vocab must not contain reserved/unassigned Tamil codepoints."""
    path = Path(vocab_json)
    if not path.exists():
        return Check("vocab_codepoints", False, f"not found: {path}")
    try:
        vocab = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return Check("vocab_codepoints", False, f"invalid JSON: {e}")
    keys = set(vocab) if isinstance(vocab, dict) else set(vocab)
    bad = sorted(k for k in keys if any(ch in RESERVED_TAMIL for ch in k))
    if bad:
        return Check("vocab_codepoints", False, f"reserved codepoints: {bad[:10]}")
    return Check("vocab_codepoints", True, "no reserved Tamil codepoints")


# --------------------------------------------------------------------------- P4
def _sources_ok(sources: Any) -> tuple[bool, str]:
    if not isinstance(sources, list) or not sources:
        return False, "sources is not a non-empty list"
    for i, src in enumerate(sources):
        if not isinstance(src, dict):
            return False, f"sources[{i}] is not an object"
        missing = [k for k in REQUIRED_SOURCE_FIELDS if not src.get(k)]
        if missing:
            return False, f"sources[{i}] missing {missing}"
        if str(src["licence"]).lower() in {"unknown", "none", "unlicensed", ""}:
            return False, f"sources[{i}] has no usable licence"
    return True, ""


def check_datasheet(path: str | Path, *, strict: bool = False) -> Check:
    """P3/P4: a datasheet must be valid JSON; strict mode requires the counts."""
    p = Path(path)
    if not p.exists():
        return Check("datasheet", False, f"not found: {p}")
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return Check("datasheet", False, f"invalid JSON: {e}")
    if not isinstance(d, dict):
        return Check("datasheet", False, "datasheet is not a JSON object")
    if not strict:
        return Check("datasheet", True, "valid JSON (run --strict for release counts)")
    missing = [k for k in REQUIRED_RELEASE_FIELDS if k not in d]
    if missing:
        return Check("datasheet", False, f"missing release fields: {missing}")
    ok, why = _sources_ok(d.get("sources"))
    if not ok:
        return Check("datasheet", False, why)
    return Check("datasheet", True, "counts + licensed, hashed sources present")


# --------------------------------------------------------------------------- all
def run_all(
    *,
    model_dir: Optional[str | Path] = None,
    datasheet: Optional[str | Path] = None,
    vocab_json: Optional[str | Path] = None,
    samples: Sequence[str] = (),
    strict_datasheet: bool = False,
    allow_swaram_merges: bool = False,
) -> PurityReport:
    report = PurityReport()
    report.checks.append(check_alphabet())
    if model_dir is not None:
        report.checks.append(
            check_no_foreign_tokenizer(model_dir, allow_swaram_merges=allow_swaram_merges)
        )
    if vocab_json is not None:
        report.checks.append(check_vocab_file(vocab_json))
    if samples:
        report.checks.append(check_segmentation(samples))
    if datasheet is not None:
        report.checks.append(check_datasheet(datasheet, strict=strict_datasheet))
    return report


DEFAULT_SAMPLES = (
    "படித்துக்கொண்டிருந்தேன்",
    "கற்போம்",
    "வாழ்க்கை",
    "ஸ்ரீ",
    "ஃ",
    "தமிழ் மொழி உலகின் மிகத் தொன்மையான மொழிகளில் ஒன்று.",
)


# --------------------------------------------------------------------------- CLI
def _read_samples(path: str | Path) -> List[str]:
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[:2000] or list(DEFAULT_SAMPLES)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="adhan-purity", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", help="model/artifact directory (P1)")
        p.add_argument("--datasheet", help="datasheet.json (P3/P4)")
        p.add_argument("--vocab", help="vocab.json to scan (P2c)")
        p.add_argument("--samples", help="text file of sample lines (P2b)")
        p.add_argument("--strict", action="store_true", help="require release counts")
        p.add_argument("--allow-swaram-merges", action="store_true")
        p.add_argument("--json", action="store_true", help="machine-readable output")

    p_model = sub.add_parser("model", help="P1 model-directory check")
    p_model.add_argument("path")
    p_model.add_argument("--allow-swaram-merges", action="store_true")
    p_model.add_argument("--json", action="store_true")

    p_data = sub.add_parser("datasheet", help="P3/P4 datasheet check")
    p_data.add_argument("path")
    p_data.add_argument("--strict", action="store_true")
    p_data.add_argument("--json", action="store_true")

    p_seg = sub.add_parser("segment", help="P2b segmentation check on a text file")
    p_seg.add_argument("path")
    p_seg.add_argument("--json", action="store_true")

    p_all = sub.add_parser("all", help="run every available check")
    add_common(p_all)

    args = parser.parse_args(argv)

    if args.cmd == "model":
        report = PurityReport()
        report.checks.append(check_alphabet())
        report.checks.append(
            check_no_foreign_tokenizer(args.path, allow_swaram_merges=args.allow_swaram_merges)
        )
    elif args.cmd == "datasheet":
        report = PurityReport()
        report.checks.append(check_datasheet(args.path, strict=args.strict))
    elif args.cmd == "segment":
        report = PurityReport()
        p = Path(args.path)
        if not p.exists():
            report.add("segmentation_lossless", False, f"not found: {p}")
        else:
            report.checks.append(check_segmentation(_read_samples(p)))
    else:
        samples = _read_samples(args.samples) if args.samples else list(DEFAULT_SAMPLES)
        report = run_all(
            model_dir=args.model,
            datasheet=args.datasheet,
            vocab_json=args.vocab,
            samples=samples,
            strict_datasheet=args.strict,
            allow_swaram_merges=args.allow_swaram_merges,
        )

    if getattr(args, "json", False):
        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
    else:
        for c in report.checks:
            print(f"{'PASS' if c.ok else 'FAIL'}  {c.name}: {c.detail}")
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
