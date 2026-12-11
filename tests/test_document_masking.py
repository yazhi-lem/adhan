"""Document-boundary masking (PF-5): packed windows must not attend across docs."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from adhan_slm.data.packing import segment_ids_from_tokens  # noqa: E402
from adhan_slm.model.transformer import (  # noqa: E402
    AdhanConfig,
    build_model,
    segment_attention_mask,
)

BOS = 1


def test_segment_ids_from_tokens_1d():
    toks = np.array([BOS, 5, 6, BOS, 7, 8])
    assert segment_ids_from_tokens(toks, BOS).tolist() == [0, 0, 0, 1, 1, 1]


def test_segment_ids_from_tokens_2d_and_no_leading_bos():
    toks = np.array([[5, 6, BOS, 7], [BOS, 2, 3, 4]])
    seg = segment_ids_from_tokens(toks, BOS)
    assert seg.shape == toks.shape
    assert seg[0].tolist() == [0, 0, 1, 1]
    assert seg[1].tolist() == [0, 0, 0, 0]


def test_segment_mask_is_causal_and_block_diagonal():
    seg = jnp.array([[0, 0, 0, 1, 1, 1]])
    mask = segment_attention_mask(seg, 6)
    assert mask.shape == (1, 1, 6, 6)
    m = np.asarray(mask[0, 0])
    # causal
    assert np.all(np.triu(m, k=1) == 0)
    # block-diagonal: no attention across the 0|1 boundary
    assert np.all(m[:3, 3:] == 0)
    assert np.all(m[3:, :3] == 0)
    # within a segment, earlier tokens are visible
    assert m[2, 0] and m[5, 3]


def _tiny_model():
    cfg = AdhanConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
        dtype="float32",
    )
    return cfg, build_model(cfg)


def test_document_two_logits_ignore_document_one():
    cfg, model = _tiny_model()
    tokens = jnp.array([[BOS, 5, 6, BOS, 7, 8]])
    seg = jnp.asarray(segment_ids_from_tokens(np.asarray(tokens), BOS))
    params = model.init(jax.random.PRNGKey(0), tokens)["params"]

    changed = tokens.at[0, 1].set(9)  # alter a token in document 1 only

    # With document masking, document 2's outputs are invariant to document 1.
    base = model.apply({"params": params}, tokens, deterministic=True, segment_ids=seg)
    shifted = model.apply({"params": params}, changed, deterministic=True, segment_ids=seg)
    assert jnp.allclose(base[0, 3:], shifted[0, 3:], atol=1e-6)

    # Without it, the same change leaks across the boundary.
    base_u = model.apply({"params": params}, tokens, deterministic=True)
    shifted_u = model.apply({"params": params}, changed, deterministic=True)
    assert not jnp.allclose(base_u[0, 3:], shifted_u[0, 3:], atol=1e-6)
