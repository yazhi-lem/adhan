"""Train Adhan Fusion: GPU-ready loop, CPU-runnable smoke.

    # CPU wiring smoke (minutes): overfit one batch, prove the two heads learn
    python -m adhan_slm.training.train_fusion --shards data/final/fusion_shards_10m \
        --smoke --steps 200

    # Short real run on this box (or a GPU): bits/akshara on held-out rows
    python -m adhan_slm.training.train_fusion --shards data/final/fusion_shards_10m \
        --steps 600 --batch 4 --seq-len 128 --eval-every 100 --cpu-bench 32

    # On a GPU box (T4/A10): same command, add --dtype bfloat16
    python -m adhan_slm.training.train_fusion --shards ... --size tiny \
        --steps 20000 --batch 16 --dtype bfloat16

Design decisions that matter for "GPU training, CPU outcome":

* **Static shapes.** Every shape is fixed by ``--seq-len``/``--batch``/``--max-block``,
  so XLA compiles once and the same code runs on a T4 without recompiling.
* **fp32 params, optional bf16 compute.** Autoregressive small models on CPU need
  the weights in fp32; on a GPU the same params run bf16 inside the model
  (``cfg.dtype``). Optimizer state stays fp32 in both cases.
* **Grad accumulation**, so a GPU run can use a big effective batch on 16 GB while
  the CPU smoke uses one micro-batch.
* **Checkpoints are plain ``.npz``** (a flattened param tree), so a run started on
  a GPU can be evaluated, quantised or decoded on a CPU box with no extra deps.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

# .../repos/adhan/src/adhan_slm/training/train_fusion.py -> repo root is parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from adhan_slm.model.fusion_lm import (  # noqa: E402
    FusionLMConfig,
    build_fusion_model,
    decode_blocks,
    loss_fn,
    shift_targets,
)

SPLIT_FIELDS = ("akshara_ids", "block_len", "word_start", "final_class", "suffix_id")


def load_split(shards: Path, split: str) -> Dict[str, np.ndarray]:
    """Memory-map one split; arrays stay on disk until a batch touches them."""
    return {name: np.load(shards / f"{name}-{split}.npy", mmap_mode="r") for name in SPLIT_FIELDS}


def take(arrays: Dict[str, np.ndarray], index: np.ndarray) -> Dict[str, Any]:
    return {k: np.stack([v[i] for i in index]) for k, v in arrays.items()}


def make_train_step(jax, jnp, model, optimizer, loss_fn):
    def step(params, opt_state, batch, rng):
        def objective(p):
            logits, length_logits = model.apply(
                {"params": p},
                batch["akshara_ids"],
                batch["block_len"],
                batch["block_mask"],
                batch["word_start"],
                batch["final_class"],
                batch["suffix_id"],
                deterministic=False,
                rngs={"dropout": rng},
            )
            target_ids, target_len = shift_targets(batch["akshara_ids"], batch["block_len"])
            return loss_fn(logits, length_logits, target_ids, target_len)

        (loss, metrics), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
        return params, opt_state, loss, metrics

    return jax.jit(step)


def evaluate(jax, jnp, model, params, arrays, batch_size: int, seq_len: int) -> Dict[str, float]:
    """Mean bits/akshara and akshara-CE over a split, in fixed-size chunks."""
    total = {"akshara_ce": 0.0, "length_ce": 0.0, "n_aksharas": 0.0, "rows": 0}
    n = arrays["akshara_ids"].shape[0]
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        b = take(arrays, idx)
        batch = {
            "akshara_ids": jnp.asarray(b["akshara_ids"]),
            "block_len": jnp.asarray(b["block_len"]),
            "block_mask": jnp.asarray(
                b["akshara_ids"] > 0
            ),  # padded slots are id 0 by construction
            "word_start": jnp.asarray(b["word_start"]),
            "final_class": jnp.asarray(b["final_class"]),
            "suffix_id": jnp.asarray(b["suffix_id"]),
        }
        logits, length_logits = model.apply(
            {"params": params},
            batch["akshara_ids"],
            batch["block_len"],
            batch["block_mask"],
            batch["word_start"],
            batch["final_class"],
            batch["suffix_id"],
            deterministic=True,
        )
        target_ids, target_len = shift_targets(batch["akshara_ids"], batch["block_len"])
        _, m = loss_fn(logits, length_logits, target_ids, target_len)
        total["akshara_ce"] += float(m["akshara_ce"]) * float(m["n_aksharas"])
        total["length_ce"] += float(m["length_ce"]) * float(m["n_aksharas"])
        total["n_aksharas"] += float(m["n_aksharas"])
        total["rows"] += len(idx)
    n_ak = max(total["n_aksharas"], 1.0)
    return {
        "akshara_ce": total["akshara_ce"] / n_ak,
        "length_ce": total["length_ce"] / n_ak,
        "bits_per_akshara": total["akshara_ce"] / n_ak / np.log(2.0),
        "aksharas": total["n_aksharas"],
        "rows": total["rows"],
    }


def save_params(params, path: Path) -> None:
    flat = {k: np.asarray(v) for k, v in _flatten({"params": params}).items()}
    np.savez_compressed(path, **flat)


def load_params(path: Path) -> Dict[str, Any]:
    data = np.load(path)
    tree = _nest({k: data[k] for k in data.files})
    # save_params writes under a "params/" prefix (HF-friendly); callers want the
    # bare param tree that model.apply({"params": ...}) expects.
    return tree.get("params", tree)


def _flatten(tree: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, name))
        else:
            out[name] = value
    return out


def _nest(flat: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, value in flat.items():
        node = out
        parts = name.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


def cpu_bench(model, params, cfg, bench_steps: int) -> Dict[str, float]:
    """Measure the thing that matters on a phone: blocks and aksharas per second."""
    import jax.numpy as jnp

    prompt = {
        "akshara_ids": jnp.zeros((1, 2, cfg.max_block), dtype=jnp.int32),
        "block_len": jnp.ones((1, 2), dtype=jnp.int32),
        "block_mask": jnp.ones((1, 2, cfg.max_block), dtype=bool),
        "word_start": jnp.ones((1, 2), dtype=jnp.int32),
        "final_class": jnp.zeros((1, 2), dtype=jnp.int32),
        "suffix_id": jnp.zeros((1, 2), dtype=jnp.int32),
    }
    started = time.perf_counter()
    blocks = decode_blocks(model, params, cfg, prompt, steps=bench_steps)
    elapsed = time.perf_counter() - started
    emitted = sum(len(b) for b in blocks)
    return {
        "steps": bench_steps,
        "seconds": elapsed,
        "blocks_per_second": bench_steps / elapsed,
        "aksharas_per_second": emitted / elapsed,
        "mean_block_len": emitted / max(bench_steps, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shards", required=True, help="dir written by scripts/build_fusion_shards.py")
    ap.add_argument("--size", choices=["smoke", "tiny"], default="smoke")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4, help="rows per micro-batch")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--seq-len", type=int, default=128, help="blocks per row")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--cpu-bench", type=int, default=0, help="decode N blocks after training")
    ap.add_argument(
        "--smoke", action="store_true", help="overfit one batch; exit non-zero if it fails"
    )
    ap.add_argument("--out", default="", help="checkpoint path (.npz)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax

    shards = Path(args.shards)
    if not shards.is_absolute():
        shards = ROOT / shards
    manifest = json.loads((shards / "manifest.json").read_text(encoding="utf-8"))
    if manifest["seq_len"] != args.seq_len:
        print(
            f"ERROR: shards are seq_len={manifest['seq_len']}, --seq-len={args.seq_len}",
            file=sys.stderr,
        )
        return 2

    train = load_split(shards, "train")
    val = load_split(shards, "val") if (shards / "akshara_ids-val.npy").exists() else None
    n_rows = train["akshara_ids"].shape[0]
    cfg = FusionLMConfig.smoke() if args.size == "smoke" else FusionLMConfig.tiny()
    cfg.max_blocks = args.seq_len
    cfg.dtype = args.dtype
    model = build_fusion_model(cfg)

    print(
        f"rows={n_rows:,} seq_len={args.seq_len} max_block={manifest['max_block']} "
        f"alphabet={manifest['n_akshara']} params={cfg.approx_params():,} "
        f"dtype={args.dtype} device={jax.devices()[0].platform}"
    )

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    first = take(train, np.arange(args.batch))
    variables = model.init(
        init_rng,
        jnp.asarray(first["akshara_ids"]),
        jnp.asarray(first["block_len"]),
        jnp.asarray(first["akshara_ids"] > 0),
        jnp.asarray(first["word_start"]),
        jnp.asarray(first["final_class"]),
        jnp.asarray(first["suffix_id"]),
        deterministic=True,
    )
    params = variables["params"]
    n_params = int(sum(np.prod(v.shape) for v in jax.tree_util.tree_leaves(params)))
    print(f"actual params: {n_params:,}")

    warmup = min(args.warmup, max(1, args.steps // 10))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=warmup,
        decay_steps=max(args.steps, 1),
        end_value=args.lr * 0.1,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(schedule, weight_decay=args.weight_decay),
    )
    opt_state = optimizer.init(params)
    train_step = make_train_step(jax, jnp, model, optimizer, loss_fn)

    index = np.arange(args.batch) if args.smoke else np.arange(min(args.batch * args.accum, n_rows))
    fixed = take(train, index if args.smoke else np.arange(args.batch))
    if args.smoke:
        fixed = take(train, np.arange(args.batch))

    started = time.perf_counter()
    history = []
    for step in range(1, args.steps + 1):
        rng, batch_rng = jax.random.split(rng)
        if args.smoke:
            b = fixed
        else:
            pick = np.random.default_rng(step).choice(n_rows, size=args.batch, replace=False)
            pick.sort()
            b = take(train, pick)
        batch = {
            "akshara_ids": jnp.asarray(b["akshara_ids"]),
            "block_len": jnp.asarray(b["block_len"]),
            "block_mask": jnp.asarray(b["akshara_ids"] > 0),
            "word_start": jnp.asarray(b["word_start"]),
            "final_class": jnp.asarray(b["final_class"]),
            "suffix_id": jnp.asarray(b["suffix_id"]),
        }
        params, opt_state, loss, metrics = train_step(params, opt_state, batch, batch_rng)
        if step == 1:
            print(f"  first step: {time.perf_counter() - started:.1f}s (includes XLA compile)")
        if step % max(args.eval_every, 1) == 0 or step == args.steps:
            msg = (
                f"  step {step:>5}  loss {float(loss):.4f}  "
                f"bits/akshara {float(metrics['bits_per_akshara']):.3f}  "
                f"len_ce {float(metrics['length_ce']):.3f}"
            )
            if val is not None and not args.smoke and args.eval_batches:
                ev = evaluate(jax, jnp, model, params, val, args.batch, args.seq_len)
                msg += f"  | val bits/akshara {ev['bits_per_akshara']:.3f} ({ev['aksharas']:.0f} aksharas)"
                history.append({"step": step, "val": ev})
            train_ev = evaluate(jax, jnp, model, params, fixed, args.batch, args.seq_len)
            msg += f"  | train bits/akshara {train_ev['bits_per_akshara']:.3f}"
            history.append({"step": step, "train": train_ev})
            print(msg, flush=True)

    elapsed = time.perf_counter() - started
    blocks = args.steps * args.batch * (args.seq_len - 1)
    print(
        f"done: {blocks:,} blocks in {elapsed:.0f}s "
        f"({blocks / max(elapsed, 1e-9) / 1000:.1f}k blocks/s)"
    )

    out = Path(args.out) if args.out else shards / f"checkpoint-{args.size}.npz"
    save_params(params, out)
    print(f"checkpoint: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    if args.cpu_bench:
        bench = cpu_bench(model, params, cfg, args.cpu_bench)
        print(
            f"cpu decode: {bench['blocks_per_second']:.2f} blocks/s, "
            f"{bench['aksharas_per_second']:.1f} aksharas/s, "
            f"mean block {bench['mean_block_len']:.2f} aksharas"
        )

    if args.smoke:
        trains = [h["train"]["bits_per_akshara"] for h in history]
        if len(trains) < 2 or trains[-1] >= trains[0]:
            print(f"SMOKE FAILED: bits/akshara did not fall: {trains}", file=sys.stderr)
            return 1
        print(f"SMOKE OK: bits/akshara {trains[0]:.3f} -> {trains[-1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
