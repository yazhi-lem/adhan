"""Adhan Fusion — the vocabulary is the Tamil alphabet; merges move inside the model.

The idea in one sentence: **a tokenizer merge is a decision the model should make,
not a table it should obey.** Swaram v4 proved we can choose merges well (0.286
tokens per akshara, no split aksharas), but a frozen merge table is still a frozen
vocabulary: it owns the model's embedding matrix, it has to be re-frozen whenever
the corpus changes, and it is the thing that makes Qwen3's 151,936-row embedding
look normal.

Adhan Fusion replaces that with two levels inside one differentiable stack:

* **Level A (akshara).** The only vocabulary. 322 Tamil aksharas, the word mark,
  94 printable ASCII characters (punctuation, digits, code-mixed Latin) and `<unk>`
  — 418 rows. Closed by construction (we measured 0.0% of 42,611 corpus aksharas
  out of inventory), and the segmenter that produces it is ours
  (:mod:`common.scripts`).
* **Level B (block).** A block is 1–8 consecutive aksharas — exactly what a merge
  table would have called a token, except the model computes it: an akshara
  encoder attends over the block's slots and the trunk runs at block granularity.
  So compute per Tamil character is the same as a subword model, while the
  vocabulary stays 323 rows.

Why this is worth doing (numbers from this repository):

===========================  ==================  ===================  =================
Embedding at d_model=256     rows                params               ratio
===========================  ==================  ===================  =================
Qwen3-1.7B                   151,936             38.9M                1 / 363
Swaram v4-64k                63,959              16.4M                1 / 153
Swaram v4-32k                31,959              8.2M                 1 / 76
**Adhan Fusion**             418                 **0.11M**            —
===========================  ==================  ===================  =================

At `d_model=256` the fusion vocabulary costs 107,008 parameters instead of 8.2M —
the parameter budget goes to the trunk, and a tokenizer re-freeze never invalidates
a checkpoint: only the block *statistics* change, and those are a training-signal
question, not an architecture question.

Level B is initialised from a v4 tokenizer for free
---------------------------------------------------
The blocks we train on can be exactly Swaram v4's pieces: `tokenize_spans` gives
each v4 token's akshara range, so a block's slot count is just its akshara count.
That means the very first Fusion model inherits the merge structure we already
measured as best-in-class, and then *learns to move it* (the block boundary is
predicted, so a bad merge can be un-learned) instead of being stuck with it.

What is deliberately **not** here
---------------------------------
No lookup table of blocks, no `merges.txt`, no subword ids in the checkpoint. The
heads predict aksharas (and the block length), so decoding is akshara-by-akshara
and the model can never emit a fragment of an akshara — the 0.0%-split property
becomes structural rather than a measured statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

from adhan_slm.common.scripts import TAMIL, akshara_inventory

#: The Tamil akshara alphabet: 12 uyir + āytam + 10 digits + 23 × 12 uyirmei.
#: Then two additions that keep the alphabet *total* on real text:
#:   * the word mark, because a space is a unit the model has to emit;
#:   * printable ASCII, because punctuation, digits and code-mixed Latin are in
#:     every Tamil corpus, and sending them to ``<unk>`` would throw away the
#:     Tanglish half of the data.
#: Anything else (emoji, other Indic scripts) becomes ``<unk>``; 417 rows total is
#: still ~1/76 of a 32k subword vocabulary.
WORD_MARK = "\u2581"
_ASCII_PRINTABLE = tuple(chr(cp) for cp in range(0x21, 0x7F))
AKSHARAS = tuple(akshara_inventory(TAMIL)) + (WORD_MARK,) + _ASCII_PRINTABLE
#: id 0 means "unknown or padding"; every real entry is 1..len(AKSHARAS), and a
#: document boundary is its own id so packing can concatenate documents safely.
UNK_AKSHARA = 0
EOS_AKSHARA = len(AKSHARAS) + 1
N_AKSHARA = len(AKSHARAS) + 2  # 0 (unk/pad) + alphabet + eos
SPECIAL_AKSHARAS = ("<pad>", "<bos>", "<eos>", "<unk>", "<mask>")

#: Block length classes: 1..MAX_BLOCK aksharas (0 is padding).
MAX_BLOCK = 8
N_BLOCK_LEN = MAX_BLOCK + 1

_AKSHARA_ID = {a: i + 1 for i, a in enumerate(AKSHARAS)}


def _suffix_index() -> dict:
    """``suffix -> small id`` (0 means "no suffix"), from the morphology inventory."""
    from adhan_slm.tokenizer.morphology import SUFFIXES

    return {s: i + 1 for i, s in enumerate(SUFFIXES)}


_SUFFIX_ID = _suffix_index()
N_SUFFIX = len(_SUFFIX_ID) + 1
# longest first, so "களுக்கு" wins over "க்கு"
_SUFFIX_BY_LENGTH = tuple(sorted(_SUFFIX_ID.items(), key=lambda kv: len(kv[0]), reverse=True))


def suffix_id(text: str) -> int:
    """Id of the longest known Tamil ending ``text`` ends with, else 0.

    A *block* is often a fragment (''ட்டில்''), so the whole-word split in
    :func:`morphology.split_suffix` would miss it; suffix detection here is a
    plain longest-suffix match, which is what the feature needs.
    """
    text = text.strip()
    for suffix, sid in _SUFFIX_BY_LENGTH:
        if text.endswith(suffix) and len(text) > len(suffix):
            return sid
    return 0


def _completing_suffix(before: str, now: str) -> int:
    """Suffix id when ``now`` ends with a known ending that ``before`` did not."""
    best = 0
    for suffix, sid in _SUFFIX_BY_LENGTH:
        if len(now) > len(suffix) and now.endswith(suffix) and not before.endswith(suffix):
            best = sid
            break
    return best


def akshara_id(akshara: str) -> int:
    """Id of one akshara; ``UNK_AKSHARA`` for anything outside the alphabet."""
    return _AKSHARA_ID.get(akshara, UNK_AKSHARA)


@dataclass(frozen=True)
class FusionConfig:
    """Shape knobs for the fused front end (independent of the trunk config)."""

    d_model: int = 256
    n_akshara: int = N_AKSHARA
    max_block: int = MAX_BLOCK
    n_final_class: int = 5  # uyir / mei / uyirmei / aytham / other
    n_suffix: int = N_SUFFIX  # known Tamil case/number endings + 0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.max_block < 1:
            raise ValueError("max_block must be >= 1")
        if self.n_akshara < 2:
            raise ValueError("the alphabet needs at least one akshara + unk")

    @property
    def akshara_params(self) -> int:
        return self.n_akshara * self.d_model

    @property
    def level_a_params(self) -> int:
        """Akshara embedding + one attention layer over the block's slots."""
        d = self.d_model
        return self.akshara_params + 4 * d * d + 2 * d

    @property
    def level_b_params(self) -> int:
        """Method features (word start, final class, suffix) + their gates."""
        return (2 + self.n_final_class + self.n_suffix) * self.d_model

    def approx_params(self) -> int:
        return self.level_a_params + self.level_b_params


def fusion_param_report(d_model: int = 256) -> dict:
    """Vocabulary cost of each candidate, for the design note and the tests."""
    return {
        "adhan_fusion": N_AKSHARA * d_model,
        "swaram_v4_32k": 31_959 * d_model,
        "swaram_v4_64k": 63_959 * d_model,
        "qwen3_1_7b": 151_936 * d_model,
    }


def build_fusion_modules(cfg: FusionConfig):
    """Construct the Flax modules. Imported lazily so the package works without JAX."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp

    class LevelA(nn.Module):
        """Akshara embedding + attention over a block's slots -> one block vector."""

        cfg: FusionConfig

        @nn.compact
        def __call__(self, akshara_ids, block_mask, deterministic: bool = True):
            """``akshara_ids`` ``[B, NB, S]``, ``block_mask`` ``[B, NB, S]`` -> ``[B, NB, d]``."""
            c = self.cfg
            emb = self.param("akshara_emb", nn.initializers.normal(0.02), (c.n_akshara, c.d_model))
            x = emb[akshara_ids]  # [B, NB, S, d]
            pos = self.param("slot_pos", nn.initializers.normal(0.02), (c.max_block, c.d_model))
            slots = akshara_ids.shape[-1]
            x = x + pos[:slots][None, None, :, :]

            # Self-attention inside the block only: a block is a syllable group, so
            # its slots belong together and must not see the next block.
            qkv = nn.Dense(3 * c.d_model, name="slot_qkv")(x)
            q, k, v = jnp.split(qkv, 3, axis=-1)
            scale = c.d_model**-0.5
            att = jnp.einsum("bnid,bnjd->bnij", q, k) * scale
            keep = block_mask[..., None, :].astype(jnp.bool_)  # [B, NB, 1, S]
            att = jnp.where(keep, att, jnp.finfo(att.dtype).min)
            att = jax.nn.softmax(att, axis=-1) * block_mask[..., None, :]
            # Attention-weighted mean over the block's slots (pool, do not keep them).
            weighted = jnp.einsum("bnij,bnjd->bnid", att, v)
            norm = jnp.maximum(block_mask.sum(-1), 1)[..., None].astype(weighted.dtype)
            pooled = nn.Dense(c.d_model, name="slot_out")(weighted.sum(-2) / norm)

            # Mean-pooled view keeps single-slot blocks exact, attention adds mixing.
            mask_f = block_mask[..., None].astype(jnp.float32)
            mean = (x * mask_f).sum(-2) / jnp.maximum(mask_f.sum(-2), 1.0)
            out = mean + pooled
            return nn.Dropout(rate=c.dropout, deterministic=deterministic)(out)

    class LevelB(nn.Module):
        """Deterministic method features: word start, final letter class, suffix id."""

        cfg: FusionConfig

        @nn.compact
        def __call__(self, word_start, final_class, suffix_id):
            c = self.cfg
            tables = (
                ("word_start", 2, word_start),
                ("final_class", c.n_final_class, final_class),
                ("suffix", c.n_suffix, suffix_id),
            )
            out = 0
            for name, size, ids in tables:
                table = self.param(f"{name}_emb", nn.initializers.normal(0.02), (size, c.d_model))
                out = out + table[ids]
            return out

    class FusionFrontend(nn.Module):
        """Level A + a zero-initialised Level B residual.

        Level A (akshara embedding + block-local attention) **must stay active**:
        gating it with a zero scalar blocks the gradient into every Level-A
        parameter (dL/da = dL/dx * gate_a), so the front end can never learn. The
        ablation unit is Level B, which enters as a residual with ``gate_b = 0``
        at step 0.

        With ``gate_b = 0`` the front end is exactly the plain Level-A baseline; a
        checkpoint comparison is therefore an ablation, not a different
        initialisation.
        """

        cfg: FusionConfig

        @nn.compact
        def __call__(
            self,
            akshara_ids,
            block_mask,
            word_start,
            final_class,
            suffix_id,
            deterministic: bool = True,
        ):
            a = LevelA(self.cfg, name="level_a")(
                akshara_ids, block_mask, deterministic=deterministic
            )
            b = LevelB(self.cfg, name="level_b")(word_start, final_class, suffix_id)
            gate_b = self.param("gate_b", nn.initializers.zeros, ())
            return a + b * gate_b

    return FusionFrontend(cfg)


def block_targets(tokenizer, text: str) -> dict:
    """Level-A/B targets for one string, from the block structure of ``tokenizer``.

    ``tokenizer`` is any Swaram-style tokenizer exposing ``tokenize_spans`` and
    ``aksharas`` (the Rust ``AksharaBPE`` or the Python ``SwaramTokenizer``). The
    v4 merge table supplies the block boundaries; the akshara alphabet supplies
    the ids. Everything is deterministic and derived — no labels to collect.
    """
    from adhan_slm.common.scripts import segment
    from adhan_slm.tokenizer import morphology
    from adhan_slm.tokenizer.swaram_tokenizer import WORD_MARK

    # The same akshara list both Swaram paths hand to `tokenize_spans`: generic
    # segmentation, with the space rendered as the word mark.
    aksharas = [WORD_MARK if a == " " else a for a in segment(text, (TAMIL,))]
    spans = tokenizer.tokenize_spans(text)
    blocks, ids, mask = [], [], []
    word_start, final_class, suffix_ids = [], [], []
    word = ""
    for span in spans:
        piece_aksharas = aksharas[span.akshara_start : span.akshara_end]
        row = [akshara_id(a) for a in piece_aksharas][:MAX_BLOCK]
        length = len(row)
        row += [UNK_AKSHARA] * (MAX_BLOCK - length)
        ids.append(row)
        mask.append([1] * length + [0] * (MAX_BLOCK - length))
        blocks.append(length)
        piece = span.piece.replace("\u2581", " ")
        stripped = piece.strip()
        # A block starts a word when it carries the word mark (or is the first block).
        word_start.append(1 if piece.startswith("\u2581") or len(blocks) == 1 else 0)
        tail = morphology.final_akshara(stripped)
        # The four classes a Tamil word can end with, plus "other".
        final_class.append(
            {"uyir": 0, "mei": 1, "uyirmei": 2, "aytham": 3}.get(
                morphology.letter_class(tail).value, 4
            )
        )
        # Suffix feature: the block is where a known ending *completes*, so the
        # signal lands on the last block of the word, not on the whole word.
        before = word
        word = (word + stripped) if not piece.startswith(WORD_MARK) else stripped
        if word_start[-1]:
            before = ""
        suffix_ids.append(_completing_suffix(before, word))
    return {
        "akshara_ids": ids,
        "block_mask": mask,
        "block_len": blocks,
        "word_start": word_start,
        "final_class": final_class,
        "suffix_id": suffix_ids,
    }
