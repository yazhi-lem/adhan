"""Tamil prosody (யாப்பிலக்கணம்) — deterministic, dependency-free.

This is the kernel behind metre-constrained generation and metre validity
scoring. It covers the six prosodic elements at the level needed to decide
whether a line is metrically well-formed:

    எழுத்து (grapheme) → அசை (asai) → சீர் (seer) → அடி (line) → தொடை (ornament)

Ported from `codetiger/tamil-yaappu-analyzer` (Apache-2.0), `src/tamil/*.rs`
and its Rust tests. The rules are the classical ones (நேரசை / நிரையசை,
குற்றியலிகரம், குற்றியலுகரம்) and the port is validated against the 1,330
Thirukural couplets in this repo's `data/raw/thirukkural/`.

What this module deliberately does **not** claim: full talai (தளை) and
eetru-seer validation for every one of the 22 metres. `is_kural_venba` is a
structural check (2 lines × 7 seer, no overflow seer). The full classifier
lives in the upstream JSON workflow; add it only with a gold set behind it.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Unicode tables (Tamil block)
# --------------------------------------------------------------------------
VOWELS = ("அ", "ஆ", "இ", "ஈ", "உ", "ஊ", "எ", "ஏ", "ஐ", "ஒ", "ஓ", "ஔ")
CONSONANTS = (
    "க",
    "ங",
    "ச",
    "ஞ",
    "ட",
    "ண",
    "த",
    "ந",
    "ன",
    "ப",
    "ம",
    "ய",
    "ர",
    "ற",
    "ல",
    "ள",
    "ழ",
    "வ",
)
GRANTHA = ("ஜ", "ஶ", "ஷ", "ஸ", "ஹ")
PULLI = "\u0bcd"
AYTHAM = "\u0b83"

KURIL_VOWELS = frozenset(("அ", "இ", "உ", "எ", "ஒ"))
NEDIL_VOWELS = frozenset(("ஆ", "ஈ", "ஊ", "ஏ", "ஐ", "ஓ", "ஔ"))
KURIL_MATRAS = frozenset(("\u0bbf", "\u0bc1", "\u0bc6", "\u0bca"))
NEDIL_MATRAS = frozenset(("\u0bbe", "\u0bc0", "\u0bc2", "\u0bc7", "\u0bc8", "\u0bcb", "\u0bcc"))

#: Word-final kuril-open syllables that are metrically absorbed.
KUTRIYALUKARAM_ENDINGS = ("கு", "சு", "டு", "து", "பு", "று")


def is_consonant(ch: str) -> bool:
    return ch in CONSONANTS or ch in GRANTHA


def is_vowel(ch: str) -> bool:
    return ch in VOWELS


def is_vowel_matra(ch: str) -> bool:
    return "\u0bbe" <= ch <= "\u0bcc"


def is_pulli(ch: str) -> bool:
    return ch == PULLI


def is_aytham(ch: str) -> bool:
    return ch == AYTHAM


def vowel_length(ch: str) -> str:
    if ch in KURIL_VOWELS:
        return "kuril"
    if ch in NEDIL_VOWELS:
        return "nedil"
    raise ValueError(f"not a Tamil vowel: {ch!r}")


def matra_vowel_length(ch: str) -> str:
    if ch in KURIL_MATRAS:
        return "kuril"
    if ch in NEDIL_MATRAS:
        return "nedil"
    raise ValueError(f"not a Tamil vowel matra: {ch!r}")


# --------------------------------------------------------------------------
# Graphemes (எழுத்து)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Grapheme:
    text: str
    kind: str  # uyir | mei | uyirmei | aytham
    mei: Optional[str] = None
    alavu: Optional[str] = None  # kuril | nedil


def extract_graphemes(word: str, *, normalize: bool = True) -> List[Grapheme]:
    """Split a word into Tamil graphemes, skipping non-Tamil characters."""
    text = unicodedata.normalize("NFC", word) if normalize else word
    chars = list(text)
    out: List[Grapheme] = []
    i = 0
    while i < len(chars):
        ch = chars[i]
        if is_aytham(ch):
            out.append(Grapheme(ch, "aytham"))
            i += 1
        elif is_vowel(ch):
            out.append(Grapheme(ch, "uyir", alavu=vowel_length(ch)))
            i += 1
        elif is_consonant(ch):
            if i + 1 < len(chars) and is_pulli(chars[i + 1]):
                out.append(Grapheme(ch + chars[i + 1], "mei", mei=ch))
                i += 2
            elif i + 1 < len(chars) and is_vowel_matra(chars[i + 1]):
                out.append(
                    Grapheme(
                        ch + chars[i + 1], "uyirmei", mei=ch, alavu=matra_vowel_length(chars[i + 1])
                    )
                )
                i += 2
            else:
                out.append(Grapheme(ch, "uyirmei", mei=ch, alavu="kuril"))
                i += 1
        else:
            i += 1  # non-Tamil / punctuation
    return out


# --------------------------------------------------------------------------
# Syllables
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Syllable:
    text: str
    alavu: str  # kuril | nedil
    is_closed: bool
    matrai: int


def _matrai(alavu: str, closed: bool) -> int:
    return {("kuril", False): 1, ("kuril", True): 2, ("nedil", False): 2, ("nedil", True): 3}[
        (alavu, closed)
    ]


def syllabify(graphemes: Sequence[Grapheme]) -> List[Syllable]:
    out: List[Syllable] = []
    i = 0
    while i < len(graphemes):
        g = graphemes[i]
        if g.kind in ("uyir", "uyirmei"):
            alavu = g.alavu or "kuril"
            text = g.text
            closed = False
            j = i + 1
            while j < len(graphemes) and graphemes[j].kind == "mei":
                if j + 1 >= len(graphemes):
                    text += graphemes[j].text
                    closed = True
                    j += 1
                elif graphemes[j + 1].kind in ("uyir", "uyirmei"):
                    break  # mei is the onset of the next syllable
                else:  # another mei / aytham -> coda
                    text += graphemes[j].text
                    closed = True
                    j += 1
            out.append(Syllable(text, alavu, closed, _matrai(alavu, closed)))
            i = j
        elif g.kind == "mei":
            if out:
                last = out[-1]
                out[-1] = Syllable(last.text + g.text, last.alavu, True, _matrai(last.alavu, True))
            else:
                out.append(Syllable(g.text, "kuril", True, 1))
            i += 1
        elif g.kind == "aytham":
            out.append(Syllable(g.text, "kuril", False, 1))
            i += 1
        else:  # pragma: no cover - extract_graphemes emits no other kind
            i += 1
    return out


# --------------------------------------------------------------------------
# Asai (அசை)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Asai:
    vagai: str  # neer | nirai
    text: str


def _is_kutriyalikaram(syl: Syllable, index: int) -> bool:
    """Non-initial ை is metrically kuril (குற்றியலிகரம்)."""
    return index > 0 and syl.alavu == "nedil" and "\u0bc8" in syl.text


def classify_asai(syllables: Sequence[Syllable]) -> List[Asai]:
    """Classify syllables into நேரசை / நிரையசை with the classical exceptions."""
    if not syllables:
        return []

    last_is_ku = (
        len(syllables) >= 2
        and syllables[-1].alavu == "kuril"
        and not syllables[-1].is_closed
        and syllables[-1].text in KUTRIYALUKARAM_ENDINGS
    )
    end = len(syllables) - 1 if last_is_ku else len(syllables)

    out: List[Asai] = []
    i = 0
    while i < end:
        syl = syllables[i]
        kuril_open = _is_kutriyalikaram(syl, i) or (syl.alavu == "kuril" and not syl.is_closed)
        if not kuril_open:
            out.append(Asai("neer", syl.text))
            i += 1
        elif i + 1 < end:
            out.append(Asai("nirai", syl.text + syllables[i + 1].text))
            i += 2
        else:
            out.append(Asai("neer", syl.text))
            i += 1

    if last_is_ku:
        ku = syllables[-1].text
        if out and out[-1].vagai == "neer":
            out[-1] = Asai("neer", out[-1].text + ku)  # absorption (குற்றியலுகரம்)
        else:
            out.append(Asai("neer", ku))
    return out


# --------------------------------------------------------------------------
# Seer (சீர்)
# --------------------------------------------------------------------------
SEER_2 = {
    ("neer", "neer"): "தேமா",
    ("nirai", "neer"): "புளிமா",
    ("neer", "nirai"): "கூவிளம்",
    ("nirai", "nirai"): "கருவிளம்",
}
SEER_3 = {
    ("neer", "neer", "neer"): "தேமாங்காய்",
    ("neer", "neer", "nirai"): "தேமாங்கனி",
    ("neer", "nirai", "neer"): "கூவிளங்காய்",
    ("neer", "nirai", "nirai"): "கூவிளங்கனி",
    ("nirai", "neer", "neer"): "புளிமாங்காய்",
    ("nirai", "neer", "nirai"): "புளிமாங்கனி",
    ("nirai", "nirai", "neer"): "கருவிளங்காய்",
    ("nirai", "nirai", "nirai"): "கருவிளங்கனி",
}


@dataclass(frozen=True)
class Seer:
    vagai: str
    category: str  # iyarseer | venseer | overflow
    asaikal: Tuple[Asai, ...]

    @property
    def asai_count(self) -> int:
        return len(self.asaikal)

    @property
    def pattern(self) -> str:
        return "_".join(a.vagai for a in self.asaikal)


def classify_seer(asaikal: Sequence[Asai]) -> Seer:
    pattern = tuple(a.vagai for a in asaikal)
    n = len(asaikal)
    if n == 0:
        return Seer("none", "overflow", ())
    if n == 1:
        vagai = "தேமா" if pattern[0] == "neer" else "புளிமா"
        return Seer(vagai, "iyarseer", tuple(asaikal))
    if n == 2:
        return Seer(SEER_2[pattern], "iyarseer", tuple(asaikal))
    if n == 3:
        return Seer(SEER_3[pattern], "venseer", tuple(asaikal))
    return Seer("overflow", "overflow", tuple(asaikal))


# --------------------------------------------------------------------------
# Word / line / verse
# --------------------------------------------------------------------------
@dataclass
class Word:
    raw: str
    asaikal: List[Asai]
    seers: List[Seer] = field(default_factory=list)

    @property
    def asai_count(self) -> int:
        return len(self.asaikal)

    @property
    def seer_count(self) -> int:
        return len(self.seers)


def seer_units(word: str) -> Tuple[List[Asai], List[Seer]]:
    """Return a token's asai and its seer grouping (1 seer per 1–3 asai).

    A token with >3 asai is an overflow compound; it is split the same way the
    upstream tool does — a 3-asai group first when the count is odd, then 2s.
    """
    syllables = syllabify(extract_graphemes(word))
    asaikal = classify_asai(syllables)
    if len(asaikal) <= 3:
        return asaikal, [classify_seer(asaikal)]

    parts: List[List[Asai]] = []
    i = 0
    if len(asaikal) % 2 == 1:
        parts.append(asaikal[0:3])
        i = 3
    while i + 1 < len(asaikal):
        parts.append(asaikal[i : i + 2])
        i += 2
    if i < len(asaikal):
        parts.append(asaikal[i:])
    return asaikal, [classify_seer(p) for p in parts]


def analyze_line(line: str) -> List[Word]:
    words: List[Word] = []
    for token in line.split():
        if not any(is_vowel(c) or is_consonant(c) or is_aytham(c) for c in token):
            continue
        asaikal, seers = seer_units(token)
        if seers:
            words.append(Word(token, asaikal, seers))
    return words


def analyze_verse(text: str) -> List[List[Word]]:
    return [analyze_line(line) for line in text.splitlines() if line.strip()]


def line_seer_count(words: Sequence[Word]) -> int:
    return sum(w.seer_count for w in words)


def line_has_overflow(words: Sequence[Word]) -> bool:
    return any(s.category == "overflow" for w in words for s in w.seers)


def is_kural_venba(text: str) -> Tuple[bool, str]:
    """Structural குறள் வெண்பா check: 2 lines, 4 + 3 seer, no overflow seer.

    A kural is 7 seer *in total*, split 4 (first line) + 3 (second). On this
    repo's 1,330-Kural corpus this check accepts 1,329; the one miss (Kural 346,
    ``யான்எனது``) is a sandhi-joined compound that needs the upstream compound
    decomposer, which is not ported yet. Record that limitation rather than
    hiding it.

    Intentionally narrower than the upstream 22-metre classifier: it does not
    validate தளை (linkage) or the final ētru-seer class. It is the gate that
    metre-constrained generation can enforce cheaply today.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) != 2:
        return False, f"expected 2 lines, got {len(lines)}"
    expected = (4, 3)
    for n, (line, want) in enumerate(zip(lines, expected), 1):
        words = analyze_line(line)
        if not words:
            return False, f"line {n} has no Tamil words"
        if line_has_overflow(words):
            return False, f"line {n} has an overflow seer"
        count = line_seer_count(words)
        if count != want:
            return False, f"line {n} has {count} seer, expected {want}"
    return True, "2 lines, 4 + 3 seer, no overflow"


def to_dict(words: Iterable[Word]) -> List[dict]:
    return [
        {
            "raw": w.raw,
            "asai": [{"vagai": a.vagai, "text": a.text} for a in w.asaikal],
            "seers": [
                {
                    "vagai": s.vagai,
                    "category": s.category,
                    "pattern": s.pattern,
                    "asai_count": s.asai_count,
                }
                for s in w.seers
            ],
        }
        for w in words
    ]
