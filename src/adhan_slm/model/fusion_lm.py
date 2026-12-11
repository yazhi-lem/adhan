"""Adhan Fusion language model: a block-level trunk over a 419-row alphabet.

The model consumes one *block* at a time (1–8 aksharas, see :mod:`model.fusion`)
and predicts the **next block**: its aksharas slot by slot and how many there are.
That is the multi-token-prediction shape, and it is what makes a tiny vocabulary
practical — one trunk step emits 1–8 aksharas, so compute per Tamil character is
governed by the block-length head, not by a frozen merge table.

Why a self-contained trunk instead of reusing ``AdhanSLM``: the plain model starts
from ``tok_emb[tokens]`` and ties the head to that matrix, which is exactly the
subword assumption Fusion removes. The block structure (pre-norm, GQA, RoPE,
SwiGLU) is the same maths, small enough to keep here, and it keeps the plain
model's checkpoints and code paths untouched.

Deliberately CPU-friendly: every shape is static, the vocabulary is 419 rows, the
default size is ~15M parameters, and the decode path is a plain Python loop over
one-token block steps (no custom kernels). A 15M-parameter model in fp32 is 60 MB
of weights, which is a phone, a Raspberry Pi 5 and this CPU box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from adhan_slm.model.fusion import (
    EOS_AKSHARA,
    N_AKSHARA,
    N_BLOCK_LEN,
    FusionConfig,
)

# --------------------------- configuration -----------------------------------


@dataclass
class FusionLMConfig:
    """Trunk + head configuration. ``approx_params()`` includes the front end."""

    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 0  # 0 = plain MHA; < n_heads = GQA (cheaper KV memory)
    d_ff: int = 1024
    max_blocks: int = 256  # context in blocks (~520 aksharas at 2.02 aksharas/block)
    rope_theta: float = 10_000.0
    dropout: float = 0.0
    max_block: int = 8
    use_akshara: bool = True
    use_morph: bool = True
    n_final_class: int = 5
    n_suffix: int = 31  # morphology.SUFFIXES + "no suffix"
    dtype: str = "float32"  # compute dtype; "bfloat16" on a GPU, fp32 on CPU

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @classmethod
    def smoke(cls) -> "FusionLMConfig":
        """~15M parameters: what the CPU smoke run trains."""
        return cls(d_model=384, n_layers=8, n_heads=8, d_ff=1024, max_blocks=128)

    @classmethod
    def tiny(cls) -> "FusionLMConfig":
        """~40M parameters: the smallest size worth renting a GPU for."""
        return cls(d_model=512, n_layers=8, n_heads=8, d_ff=1536, max_blocks=256)

    def approx_params(self) -> int:
        d, dh = self.d_model, self.d_model // self.n_heads
        attn = 2 * d * d + 2 * d * self.kv_heads * dh
        mlp = 3 * d * self.d_ff
        block = attn + mlp + 2 * d
        head = N_AKSHARA * d + self.max_block * d + N_BLOCK_LEN * d
        front = FusionConfig(
            d_model=d,
            n_akshara=N_AKSHARA,
            max_block=self.max_block,
            n_final_class=self.n_final_class,
            n_suffix=self.n_suffix,
        ).approx_params()
        return self.n_layers * block + head + 2 * d + front


# --------------------------- the model --------------------------------------


def build_fusion_model(cfg: FusionLMConfig):
    """Construct the Flax module (JAX imported lazily)."""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp

    from adhan_slm.model.fusion import build_fusion_modules

    fusion_cfg = FusionConfig(
        d_model=cfg.d_model,
        n_akshara=N_AKSHARA,
        max_block=cfg.max_block,
        n_final_class=cfg.n_final_class,
        n_suffix=cfg.n_suffix,
        dropout=cfg.dropout,
    )

    def rms_norm(x, weight, eps: float = 1e-6):
        var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
        return (x * jax.lax.rsqrt(var + eps)).astype(x.dtype) * weight

    def rope(x, theta: float, offset: int = 0):
        # x: [B, T, H, D] -> rotate half-split pairs (GPT-NeoX style), shared by q/k.
        t = x.shape[1]
        dh = x.shape[-1]
        half = dh // 2
        freqs = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
        pos = jnp.arange(offset, offset + t, dtype=jnp.float32)[:, None]
        ang = pos * freqs[None, :]
        cos = jnp.cos(ang)[None, :, None, :]
        sin = jnp.sin(ang)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        out = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
        return out.astype(x.dtype)

    class Block(nn.Module):
        hidden: int
        heads: int
        kv_heads: int
        d_ff: int
        dropout: float

        @nn.compact
        def __call__(self, x, mask, deterministic: bool = True, offset: int = 0):
            d, h, kh = self.hidden, self.heads, self.kv_heads
            dh = d // h
            n1 = self.param("norm1", nn.initializers.ones, (d,))
            qkv = nn.Dense(d + 2 * kh * dh, name="qkv")(rms_norm(x, n1))
            q, k, v = jnp.split(qkv, [d, d + kh * dh], axis=-1)
            q = q.reshape(*q.shape[:2], h, dh)
            k = k.reshape(*k.shape[:2], kh, dh)
            v = v.reshape(*v.shape[:2], kh, dh)
            q, k = rope(q, 10_000.0, offset), rope(k, 10_000.0, offset)
            rep = h // kh
            k, v = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2)
            att = jnp.einsum("bqhd,bkhd->bhqk", q, k) * (dh**-0.5)
            if mask is not None:
                att = jnp.where(mask[:, :, : att.shape[-1]], att, jnp.finfo(att.dtype).min)
            att = jax.nn.softmax(att, axis=-1)
            ctx = jnp.einsum("bhqk,bkhd->bqhd", att, v).reshape(*q.shape[:2], d)
            x = x + nn.Dropout(self.dropout, deterministic=deterministic)(
                nn.Dense(d, name="attn_out")(ctx)
            )
            n2 = self.param("norm2", nn.initializers.ones, (d,))
            h1 = nn.Dense(2 * self.d_ff, name="mlp_in")(rms_norm(x, n2))
            gate, up = jnp.split(h1, 2, axis=-1)
            x = x + nn.Dropout(self.dropout, deterministic=deterministic)(
                nn.Dense(d, name="mlp_out")(jax.nn.silu(gate) * up)
            )
            return x

    class FusionLM(nn.Module):
        cfg: FusionLMConfig

        @nn.compact
        def __call__(
            self,
            akshara_ids,
            block_len,
            block_mask,
            word_start,
            final_class,
            suffix_id,
            deterministic: bool = True,
        ):
            """Logits for the *next* block: ``[B, T, max_block, N_AKSHARA]`` + length.

            ``block_len``/``block_mask`` describe the input block (its slots), so they
            feed the front end; they are not the target.
            """
            c = self.cfg
            front = build_fusion_modules(fusion_cfg)
            x = front(
                akshara_ids,
                block_mask,
                word_start,
                final_class,
                suffix_id,
                deterministic=deterministic,
            )
            x = x.astype(jnp.dtype(c.dtype))
            t = x.shape[1]
            causal = jnp.tril(jnp.ones((t, t), dtype=bool))[None, None, :, :]
            for i in range(c.n_layers):
                x = Block(
                    c.d_model,
                    c.n_heads,
                    c.kv_heads,
                    c.d_ff,
                    c.dropout,
                    name=f"block_{i}",
                )(x, causal, deterministic=deterministic)
            x = rms_norm(x, self.param("norm_f", nn.initializers.ones, (c.d_model,)))

            # Shared akshara head applied at each of the next block's slots: the slot
            # index is an additive position, so the head costs one Dense, not eight.
            slot_pos = self.param(
                "next_slot_pos", nn.initializers.normal(0.02), (c.max_block, c.d_model)
            )
            head = nn.Dense(N_AKSHARA, name="akshara_head")
            logits = jnp.stack(
                [head(x + slot_pos[i]) for i in range(c.max_block)], axis=2
            )  # [B, T, max_block, N_AKSHARA]
            length_logits = nn.Dense(N_BLOCK_LEN, name="length_head")(x)
            return logits, length_logits

    return FusionLM(cfg)


# --------------------------- batch tensors ----------------------------------


def batch_from_arrays(arrays: Dict[str, Any], start: int, size: int) -> Dict[str, Any]:
    """Slice a dict of ``[N, T, ...]`` arrays into a batch (numpy -> jax at call time)."""
    return {k: v[start : start + size] for k, v in arrays.items()}


def shift_targets(akshara_ids, block_len):
    """Next-block targets: block ``i`` predicts block ``i+1``'s aksharas and length.

    The last position has no successor, so it is masked out of the loss by
    ``target_len == 0``; that keeps packing simple (documents are separated by an
    EOS block, so the "no successor" case is only the final padding).
    """
    next_ids = akshara_ids[:, 1:]
    next_len = block_len[:, 1:]
    return next_ids, next_len


def loss_fn(logits, length_logits, target_ids, target_len):
    """Masked cross-entropy for the next block: its aksharas and its length.

    ``target_ids``/``target_len`` are pre-shifted (``shift_targets``), so position
    ``i`` of the trunk predicts target block ``i``. Both are ``T-1`` long, one less
    than the logits, which is why the logits are sliced here rather than growing a
    second shifting convention.
    """
    import jax.numpy as jnp

    t_target = target_ids.shape[1]
    logits = logits[:, :t_target]
    length_logits = length_logits[:, :t_target]
    s, v = logits.shape[2], logits.shape[3]

    # Akshara loss: every slot up to the target length, weighted equally per akshara.
    slot_mask = (jnp.arange(s)[None, None, :] < target_len[..., None]).astype(jnp.float32)
    labels = jnp.clip(target_ids, 0, v - 1)
    logp = jax_log_softmax(logits)
    picked = jnp.take_along_axis(logp, labels[..., None], axis=-1)[..., 0]
    tok_loss = -(picked * slot_mask).sum() / jnp.maximum(slot_mask.sum(), 1.0)

    # Length loss: only where a successor block exists (target_len > 0).
    len_mask = (target_len > 0).astype(jnp.float32)
    len_logp = jax_log_softmax(length_logits)
    len_picked = jnp.take_along_axis(
        len_logp, jnp.clip(target_len, 0, N_BLOCK_LEN - 1)[..., None], axis=-1
    )[..., 0]
    len_loss = -(len_picked * len_mask).sum() / jnp.maximum(len_mask.sum(), 1.0)

    total = tok_loss + 0.5 * len_loss
    n_aksharas = jnp.maximum(slot_mask.sum(), 1.0)
    return total, {
        "akshara_ce": tok_loss,
        "length_ce": len_loss,
        "bits_per_akshara": tok_loss / jnp.log(2.0),
        "n_aksharas": n_aksharas,
    }


def jax_log_softmax(x):
    import jax

    return jax.nn.log_softmax(x, axis=-1)


# --------------------------- decoding (CPU path) -----------------------------


def decode_blocks(model, params, cfg: FusionLMConfig, prompt_arrays: Dict[str, Any], steps: int):
    """Greedy block decode on CPU: one trunk step per block, 1–max_block aksharas out.

    Returns a list of blocks, each a list of akshara ids. No KV cache: the smoke
    model's context is 128 blocks, so a full re-run per step is cheaper than the
    code a cache would need (and it keeps this path trivially correct).
    """
    import jax.numpy as jnp

    state = {k: jnp.asarray(v) for k, v in prompt_arrays.items()}
    out: List[List[int]] = []
    for _ in range(steps):
        logits, len_logits = model.apply(
            {"params": params}, *state_values(state), deterministic=True
        )
        k = int(jnp.argmax(len_logits[0, -1]))
        k = max(1, min(k, cfg.max_block))
        ids = [int(jnp.argmax(logits[0, -1, i])) for i in range(k)]
        out.append(ids)
        # Append the new block as the next input block.
        padded = ids + [0] * (cfg.max_block - len(ids))
        # Every appended value is [1, 1, ...] so it concatenates with [1, T, ...].
        for name, value in (
            ("akshara_ids", jnp.asarray([[padded]])),
            ("block_len", jnp.asarray([[len(ids)]])),
            ("block_mask", jnp.asarray([[[1] * len(ids) + [0] * (cfg.max_block - len(ids))]])),
            ("word_start", jnp.asarray([[0]])),
            ("final_class", jnp.asarray([[4]])),
            ("suffix_id", jnp.asarray([[0]])),
        ):
            state[name] = jnp.concatenate([state[name], value], axis=1)
        # Keep the context bounded so shapes stay static.
        if state["akshara_ids"].shape[1] > cfg.max_blocks:
            for name in state:
                state[name] = state[name][:, -cfg.max_blocks :]
    return out


def state_values(state: Dict[str, Any]) -> Tuple[Any, ...]:
    """Argument order of :class:`FusionLM.__call__`."""
    return (
        state["akshara_ids"],
        state["block_len"],
        state["block_mask"],
        state["word_start"],
        state["final_class"],
        state["suffix_id"],
    )


__all__ = [
    "EOS_AKSHARA",
    "FusionLMConfig",
    "N_AKSHARA",
    "batch_from_arrays",
    "build_fusion_model",
    "decode_blocks",
    "loss_fn",
    "shift_targets",
    "state_values",
]
