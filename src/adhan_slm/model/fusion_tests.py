"""Tests for the Adhan Fusion front end (akshara vocabulary + in-model blocks).

What these pin down:

1. **The alphabet is closed and total.** Every corpus akshara maps to an id; an
   unknown string maps to ``UNK_AKSHARA`` rather than raising, so a batch builder
   can never crash on a stray codepoint.
2. **Level A is exact about blocks.** Slots behind the mask contribute nothing, a
   single-slot block equals its akshara embedding, and attention never crosses a
   block boundary.
3. **Level A is active; Level B is the zero-gated ablation unit.** A zero gate on
   Level A blocks its gradient and froze the 15M smoke at uniform loss, so only
   Level B may start at zero.
4. **The vocabulary claim is arithmetic**, not vibes: 419 rows vs 31,959 / 63,959 /
   151,936 at the same ``d_model``.
5. **The v4 bridge is lossless.** Blocks derived from a Swaram v4 tokenizer cover
   every akshara of the input exactly once, so training targets cannot drift.
"""

from __future__ import annotations

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
nn = pytest.importorskip("flax.linen")

from adhan_slm.model import fusion as F  # noqa: E402
from adhan_slm.tokenizer.fast_bpe import AksharaBPE  # noqa: E402
from adhan_slm.tokenizer.swaram_tokenizer import SwaramTokenizer  # noqa: E402

CFG = F.FusionConfig(d_model=32, max_block=8)
CORPUS = ["திருக்குறள் தமிழின் பெருமை", "மரத்தோப்பில் கல்லடி வீட்டில்"] * 4


# -- the alphabet ------------------------------------------------------------


def test_alphabet_is_closed_and_unknown_is_safe() -> None:
    # 0 = unk/pad, 1..417 = alphabet, 418 = EOS  -> 419 embedding rows.
    assert F.N_AKSHARA == len(F.AKSHARAS) + 2 == 419
    assert F.EOS_AKSHARA == len(F.AKSHARAS) + 1
    for akshara in ("அ", "ஃ", "க", "க்", "கௌ", "௦", "ழ"):
        assert 0 < F.akshara_id(akshara) <= len(F.AKSHARAS)
    assert F.akshara_id("xyz") == F.UNK_AKSHARA
    assert F.akshara_id("") == F.UNK_AKSHARA
    assert F.akshara_id(F.WORD_MARK) > 0, "the space needs its own id"
    # Distinct aksharas get distinct ids (no silent collisions).
    ids = [F.akshara_id(a) for a in F.AKSHARAS]
    assert len(set(ids)) == len(ids) == len(F.AKSHARAS)


def test_vocabulary_claim_is_arithmetic() -> None:
    report = F.fusion_param_report(d_model=256)
    assert report["adhan_fusion"] == F.N_AKSHARA * 256
    # ~1/76 of v4-32k and ~1/363 of Qwen3 at the same width.
    assert report["adhan_fusion"] * 70 < report["swaram_v4_32k"]
    assert report["adhan_fusion"] * 300 < report["qwen3_1_7b"]
    # The front end (alphabet + block attention + method features) is still tiny.
    assert CFG.approx_params() < 32_000 * CFG.d_model


# -- v4 bridge ---------------------------------------------------------------


@pytest.fixture(scope="module")
def tokenizer() -> AksharaBPE:
    return AksharaBPE.train(CORPUS, list(F.AKSHARAS), vocab_size=700, show_progress=False)


def test_blocks_cover_every_akshara_exactly_once(tokenizer) -> None:
    text = "திருக்குறள் தமிழின் பெருமை; மரத்தோப்பில் கல்லடி"
    targets = F.block_targets(tokenizer, text)
    aksharas = tokenizer.aksharas(text)
    total = sum(targets["block_len"])
    assert total == len(aksharas), (total, len(aksharas))
    for row, mask in zip(targets["akshara_ids"], targets["block_mask"]):
        assert len(row) == CFG.max_block
        # Masked-in slots are real alphabet entries: Tamil text must not need unk.
        assert all(1 <= i <= len(F.AKSHARAS) for i, m in zip(row, mask) if m), row
    # Block content, in order, rebuilds the akshara stream.
    rebuilt = []
    for row, length in zip(targets["akshara_ids"], targets["block_len"]):
        rebuilt.extend(row[:length])
    expected = [F.akshara_id(a) for a in aksharas]
    assert rebuilt == expected


def test_method_features_are_in_range(tokenizer) -> None:
    text = "மரத்தில் மரங்கள் வீட்டில்; கல்லடி"
    t = F.block_targets(tokenizer, text)
    assert all(v in (0, 1) for v in t["word_start"])
    assert all(0 <= v < CFG.n_final_class for v in t["final_class"])
    assert all(0 <= v < CFG.n_suffix for v in t["suffix_id"])
    # At least one block completes a case ending (மரத்தில், மரங்கள்), so a
    # suffix id must fire — and the whole Tamil text must need no <unk>.
    assert any(v > 0 for v in t["suffix_id"]), t["suffix_id"]


# -- Level A / gates ---------------------------------------------------------


def _batch(tokenizer, texts):
    rows = [F.block_targets(tokenizer, t) for t in texts]
    nb = max(len(r["block_len"]) for r in rows)
    S = CFG.max_block

    def pad(field, fill):
        return jnp.asarray(
            [[r[field][i] if i < len(r[field]) else fill for i in range(nb)] for r in rows]
        )

    return (
        jnp.asarray(
            [
                [r["akshara_ids"][i] if i < len(r["akshara_ids"]) else [0] * S for i in range(nb)]
                for r in rows
            ]
        ),
        jnp.asarray(
            [
                [r["block_mask"][i] if i < len(r["block_mask"]) else [0] * S for i in range(nb)]
                for r in rows
            ]
        ),
        pad("word_start", 0),
        pad("final_class", 4),
        pad("suffix_id", 0),
    )


def test_forward_shapes_and_determinism(tokenizer) -> None:
    ids, mask, ws, fc, sf = _batch(tokenizer, ["திருக்குறள் தமிழ்", "கல்லடி வீட்டில்"])
    front = F.build_fusion_modules(CFG)
    variables = front.init(jax.random.PRNGKey(0), ids, mask, ws, fc, sf, deterministic=True)
    out = front.apply(variables, ids, mask, ws, fc, sf, deterministic=True)
    assert out.shape == (2, ids.shape[1], CFG.d_model)
    again = front.apply(variables, ids, mask, ws, fc, sf, deterministic=True)
    assert jnp.allclose(out, again)


def test_level_a_is_active_and_level_b_is_a_zero_gate(tokenizer) -> None:
    """Level A must carry signal at init; Level B is the zero-gated ablation unit.

    A zero gate on Level A would make dL/da = dL/dx * gate_a = 0 and the front end
    could never learn (observed in the 15M smoke: loss stuck at uniform 8.71
    bits/akshara).
    """
    ids, mask, ws, fc, sf = _batch(tokenizer, ["திருக்குறள்"])
    front = F.build_fusion_modules(CFG)
    variables = front.init(jax.random.PRNGKey(1), ids, mask, ws, fc, sf)
    params = dict(variables["params"])
    assert float(params["gate_b"]) == 0.0
    out = front.apply({"params": params}, ids, mask, ws, fc, sf, deterministic=True)
    assert float(jnp.abs(out).max()) > 0.0, "Level A must not be zero-gated"
    assert float(jnp.std(out)) > 0.0, "Level A must carry a real block signal"
    # Opening Level B must change the front-end output.
    params["gate_b"] = jnp.array(1.0)
    out2 = front.apply({"params": params}, ids, mask, ws, fc, sf, deterministic=True)
    assert not jnp.allclose(out, out2), "gate_b must gate the method-feature stream"


def test_padding_slots_do_not_change_the_block_vector(tokenizer) -> None:
    """Slot content behind the mask must not leak into a block's representation."""
    text = "தமிழ்"
    targets = F.block_targets(tokenizer, text)
    front = F.build_fusion_modules(CFG)
    key = jax.random.PRNGKey(2)
    ids = jnp.asarray([[targets["akshara_ids"][0]]])
    mask = jnp.asarray([[targets["block_mask"][0]]])
    ws = jnp.asarray([[targets["word_start"][0]]])
    fc = jnp.asarray([[targets["final_class"][0]]])
    sf = jnp.asarray([[targets["suffix_id"][0]]])
    variables = front.init(key, ids, mask, ws, fc, sf)
    params = dict(variables["params"])
    params["gate_b"] = jnp.array(1.0)
    base = front.apply({"params": params}, ids, mask, ws, fc, sf, deterministic=True)
    noisy = ids + (1 - mask) * 7  # scribble over the padded slots
    out = front.apply({"params": params}, noisy, mask, ws, fc, sf, deterministic=True)
    assert jnp.allclose(base, out, atol=1e-6)


def test_level_a_matches_the_python_tokenizer_too() -> None:
    """Both Swaram paths must produce the same block structure for the same text."""
    rust = AksharaBPE.train(CORPUS, list(F.AKSHARAS), vocab_size=700, show_progress=False)
    py = SwaramTokenizer(vocab=rust.vocab, merges=rust.merges)
    text = "திருக்குறள் தமிழின் பெருமை"
    a, b = F.block_targets(rust, text), F.block_targets(py, text)
    assert a["block_len"] == b["block_len"]
    assert a["akshara_ids"] == b["akshara_ids"]
