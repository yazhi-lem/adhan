"""Tests for the purity gates (P1, P2, P4). No JAX, no network, no corpus."""

import json

import pytest

from adhan_slm.purity import (
    DEFAULT_SAMPLES,
    PurityReport,
    check_alphabet,
    check_datasheet,
    check_no_foreign_tokenizer,
    check_segmentation,
    check_vocab_file,
    main,
    run_all,
)


# --- P2 arithmetic -----------------------------------------------------------
def test_alphabet_is_closed_and_arithmetic_is_right():
    check = check_alphabet()
    assert check.ok, check.detail
    assert "107,264" in check.detail


def test_alphabet_rows_match_the_model():
    from adhan_slm.model.fusion import AKSHARAS, N_AKSHARA

    assert len(AKSHARAS) == 417
    assert N_AKSHARA == 419
    assert N_AKSHARA * 256 == 107_264


# --- P2 segmentation ---------------------------------------------------------
def test_segmentation_is_lossless_on_sandhi_heavy_tamil():
    check = check_segmentation(DEFAULT_SAMPLES)
    assert check.ok, check.detail


def test_segmentation_reports_a_split_akshara(monkeypatch):
    # Force segment() to split a unit on the second call, proving the gate fires.
    import adhan_slm.common.scripts as scripts

    calls = {"n": 0}
    real = scripts.segment

    def fake(text, scripts_):
        calls["n"] += 1
        if text == "கை" and calls["n"] > 1:
            return ["க", "ை"]
        return real(text, scripts_)

    monkeypatch.setattr("adhan_slm.common.scripts.segment", fake)
    check = check_segmentation(["கை"])
    assert not check.ok
    assert "split" in check.detail.lower()


# --- P1 foreign tokenizer ----------------------------------------------------
def test_empty_model_dir_passes(tmp_path):
    assert check_no_foreign_tokenizer(tmp_path).ok


def test_hf_tokenizer_fails(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    check = check_no_foreign_tokenizer(tmp_path)
    assert not check.ok
    assert "tokenizer.json" in check.detail


def test_swaram_merges_allowed_only_on_request(tmp_path):
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    assert not check_no_foreign_tokenizer(tmp_path).ok
    assert check_no_foreign_tokenizer(tmp_path, allow_swaram_merges=True).ok


# --- P2c vocab codepoints ----------------------------------------------------
def test_vocab_with_reserved_codepoint_fails(tmp_path):
    vocab = {"<unk>": 0, "\u0bc3": 1}
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    check = check_vocab_file(p)
    assert not check.ok
    assert "reserved" in check.detail


def test_clean_vocab_passes(tmp_path):
    vocab = {"<unk>": 0, "க": 1, "ை": 2}
    p = tmp_path / "vocab.json"
    p.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    assert check_vocab_file(p).ok


# --- P4 datasheet ------------------------------------------------------------
def _release_datasheet():
    return {
        "documents": 100,
        "duplicates_removed": 7,
        "leaks_removed": 3,
        "pii_removed": 0,
        "benchmarks": ["thirukkural", "indicqa"],
        "sources": [{"name": "IndicCorpV2", "licence": "CC-BY-4.0", "sha256": "abc"}],
    }


def test_strict_datasheet_requires_counts(tmp_path):
    p = tmp_path / "datasheet.json"
    p.write_text(json.dumps({"documents": 1}), encoding="utf-8")
    assert check_datasheet(p).ok  # non-strict: valid JSON is enough
    assert not check_datasheet(p, strict=True).ok


def test_strict_datasheet_passes_with_counts_and_sources(tmp_path):
    p = tmp_path / "datasheet.json"
    p.write_text(json.dumps(_release_datasheet()), encoding="utf-8")
    assert check_datasheet(p, strict=True).ok


def test_strict_datasheet_rejects_unlicensed_source(tmp_path):
    d = _release_datasheet()
    d["sources"][0]["licence"] = "unknown"
    p = tmp_path / "datasheet.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    check = check_datasheet(p, strict=True)
    assert not check.ok
    assert "licence" in check.detail


# --- report + CLI ------------------------------------------------------------
def test_report_aggregates():
    r = PurityReport()
    r.add("a", True)
    r.add("b", False, "nope")
    assert not r.ok
    assert r.as_dict()["checks"][1]["detail"] == "nope"


def test_run_all_defaults():
    r = run_all(samples=list(DEFAULT_SAMPLES))
    assert r.ok, r.as_dict()


def test_cli_model_exit_code(tmp_path, capsys):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert main(["model", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out


def test_cli_segment_exit_code(tmp_path):
    p = tmp_path / "sample.txt"
    p.write_text("கற்போம்\nவாழ்க்கை\n", encoding="utf-8")
    assert main(["segment", str(p)]) == 0


@pytest.mark.parametrize("name", ["model", "datasheet", "segment"])
def test_cli_subcommands_report_missing_path(name, tmp_path):
    # Unknown paths should report a failure, not raise a traceback.
    p = tmp_path / "missing"
    assert main([name, str(p)]) == 1


def test_cli_all_defaults_pass():
    assert main(["all"]) == 0
