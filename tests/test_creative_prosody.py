"""Prosody kernel tests: classical asai/seer cases and the 1,330-Kural corpus.

Rules are ported from codetiger/tamil-yaappu-analyzer (Apache-2.0) and checked
against its Rust unit tests plus this repo's Thirukkural data.
"""

import json
from pathlib import Path

import pytest

from adhan_slm.creative.prosody import (
    analyze_line,
    analyze_verse,
    classify_asai,
    classify_seer,
    extract_graphemes,
    is_kural_venba,
    line_has_overflow,
    line_seer_count,
    syllabify,
)

KURAL = Path(__file__).resolve().parents[1] / "data/raw/thirukkural/thirukkural_harness_data.json"
KURAL_CLEAN = Path(__file__).parent / "data/kural_clean.json"


def asai(word):
    return [(a.vagai, a.text) for a in classify_asai(syllabify(extract_graphemes(word)))]


# --- grapheme / syllable ----------------------------------------------------
@pytest.mark.parametrize(
    "word,kind,alavu",
    [
        ("அ", "uyir", "kuril"),
        ("ஆ", "uyir", "nedil"),
        ("க்", "mei", None),
        ("கா", "uyirmei", "nedil"),
        ("க", "uyirmei", "kuril"),
        ("ஃ", "aytham", None),
    ],
)
def test_grapheme_types(word, kind, alavu):
    g = extract_graphemes(word)
    assert len(g) == 1 and g[0].kind == kind and g[0].alavu == alavu


def test_syllabify_closed_vs_open():
    assert [s.text for s in syllabify(extract_graphemes("பகவன்"))] == ["ப", "க", "வன்"]
    assert [s.matrai for s in syllabify(extract_graphemes("பகவன்"))] == [1, 1, 2]
    assert [s.text for s in syllabify(extract_graphemes("எழுத்தெல்லாம்"))] == [
        "எ",
        "ழுத்",
        "தெல்",
        "லாம்",
    ]


# --- asai (the Rust upstream's own unit cases) ------------------------------
@pytest.mark.parametrize(
    "word,expected",
    [
        ("அகர", [("nirai", "அக"), ("neer", "ர")]),
        ("ஆதி", [("neer", "ஆ"), ("neer", "தி")]),
        ("பகவன்", [("nirai", "பக"), ("neer", "வன்")]),
        (
            "எழுத்தெல்லாம்",
            [("nirai", "எழுத்"), ("neer", "தெல்"), ("neer", "லாம்")],
        ),
        ("உலகு", [("nirai", "உல"), ("neer", "கு")]),
    ],
)
def test_asai_cases(word, expected):
    assert asai(word) == expected


# --- seer naming ------------------------------------------------------------
@pytest.mark.parametrize(
    "pattern,vagai,category",
    [
        (("neer", "neer"), "தேமா", "iyarseer"),
        (("nirai", "neer"), "புளிமா", "iyarseer"),
        (("neer", "nirai"), "கூவிளம்", "iyarseer"),
        (("nirai", "nirai"), "கருவிளம்", "iyarseer"),
        (("neer", "neer", "neer"), "தேமாங்காய்", "venseer"),
        (("nirai", "nirai", "nirai"), "கருவிளங்கனி", "venseer"),
    ],
)
def test_seer_names(pattern, vagai, category):
    from adhan_slm.creative.prosody import Asai

    seer = classify_seer([Asai(p, "") for p in pattern])
    assert (seer.vagai, seer.category) == (vagai, category)


def test_overflow_is_not_a_seer():
    from adhan_slm.creative.prosody import Asai

    for n in (4, 5, 8):
        seer = classify_seer([Asai("neer", "")] * n)
        assert seer.category == "overflow"


def test_overflow_detected_in_a_word():
    from adhan_slm.creative.prosody import Asai, Word

    bad = Word("x", [], [classify_seer([Asai("neer", "")] * 4)])
    assert line_has_overflow([bad])


# --- kural corpus -----------------------------------------------------------
def _kurals():
    if not KURAL.exists():
        pytest.skip("Thirukkural data not present")
    data = json.loads(KURAL.read_text(encoding="utf-8"))
    return [f"{d['line1']}\n{d['line2']}" if isinstance(d, dict) else d for d in data]


def test_clean_kural_fixture_all_pass():
    kurals = json.loads(KURAL_CLEAN.read_text(encoding="utf-8"))
    misses = [(k, is_kural_venba(k)[1]) for k in kurals if not is_kural_venba(k)[0]]
    assert not misses, misses


def test_kural_corpus_structural_pass_rate():
    kurals = _kurals()
    passed = [k for k in kurals if is_kural_venba(k)[0]]
    # The repo's harness data splits some sandhi compounds with spaces
    # (e.g. "மற்றுஅதன்" as "மற்று அதன்"); those lines legitimately fail the
    # 4+3 seer gate. The clean fixture above is the correctness test; here we
    # require the kernel to parse the messy corpus without crashing and to
    # accept the overwhelming majority.
    assert len(passed) >= 1300, f"{len(passed)}/{len(kurals)} kurals passed the 4+3 seer gate"
    assert len(kurals) - len(passed) <= 40


def test_line_counts_on_kural_1():
    words = analyze_line("அகர முதல எழுத்தெல்லாம் ஆதி")
    assert line_seer_count(words) == 4
    assert not line_has_overflow(words)


def test_verse_analysis_shape():
    verse = analyze_verse("அகர முதல எழுத்தெல்லாம் ஆதி\nபகவன் முதற்றே உலகு")
    assert len(verse) == 2
    assert [line_seer_count(line) for line in verse] == [4, 3]


def test_non_kural_is_rejected():
    ok, why = is_kural_venba("இது ஒரு தவறான கவிதை\nமிகவும் சிறியது")
    assert not ok and "seer" in why
