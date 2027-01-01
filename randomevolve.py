#!/usr/bin/env python3
"""RandomEvolve: generate randomly initialised Llama-style LLMs of any size.

Examples:
  python randomevolve.py --params 10M  --out tiny
  python randomevolve.py --params 1.5B --out mid --dtype bf16
  python randomevolve.py --size 4GB    --out four_gig --dtype f16
  python randomevolve.py --params 7B --dry-run
  python randomevolve.py --layers 12 --hidden 768 --out custom

Only needs numpy. Weights are streamed to disk, so RAM use stays small.
"""
import argparse
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

DTYPES = {"f32": ("F32", 4, "float32"),
          "f16": ("F16", 2, "float16"),
          "bf16": ("BF16", 2, "bfloat16")}
UNITS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
BYTE_VOCAB = 259          # 256 bytes + <pad>, <s>, </s>
CHUNK = 1 << 22           # values generated per step (~16 MB in float32)


# ---------------------------------------------------------------- sizing ----

def parse_params(text):
    t = text.strip().upper()
    if t and t[-1] in UNITS:
        return int(float(t[:-1]) * UNITS[t[-1]])
    return int(float(t))


def parse_bytes(text):
    t = text.strip().upper()
    for suffix, mult in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if t.endswith(suffix):
            return int(float(t[:-2]) * mult)
    return int(float(t))


def head_layout(hidden):
    head_dim = 32 if hidden < 512 else 64 if hidden < 4096 else 128
    heads = max(1, hidden // head_dim)
    kv_heads = heads
    if heads >= 16:            # grouped attention: kv heads must divide heads
        kv_heads = next(k for k in range(heads // 4, 0, -1) if heads % k == 0)
    return head_dim, heads, kv_heads


def count_params(c):
    d, v, ff = c["hidden_size"], c["vocab_size"], c["intermediate_size"]
    attn = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    layer = 2 * d * attn + 2 * d * kv + 3 * d * ff + 2 * d
    return 2 * v * d + c["num_hidden_layers"] * layer + d


def make_config(hidden, layers, vocab, ff=None, heads=None):
    head_dim, auto_heads, kv_heads = head_layout(hidden)
    if heads:
        if hidden % heads or (hidden // heads) % 2:
            sys.exit("--hidden must divide by --heads with an even result")
        head_dim, auto_heads = hidden // heads, heads
        kv_heads = heads
    return {"vocab_size": vocab, "hidden_size": hidden,
            "num_hidden_layers": layers, "num_attention_heads": auto_heads,
            "num_key_value_heads": kv_heads, "head_dim": head_dim,
            "intermediate_size": ff or max(8, round(hidden * 8 / 3 / 8) * 8)}


def solve_config(target, vocab):
    """Find a sensibly shaped model whose parameter count is closest to target."""
    best, best_score = None, float("inf")
    for hidden in range(32, 32769, 32):
        head_dim = head_layout(hidden)[0]
        if hidden % head_dim:
            continue
        if 2 * vocab * hidden > target * 1.05:
            break                      # embeddings alone are already too big
        ideal_layers = max(1, min(160, round(hidden / 128)))
        if hidden < 512:
            ideal_layers = max(2, round(hidden / 48))
        lo, hi = max(1, ideal_layers // 2), ideal_layers * 2 + 2
        for layers in range(lo, hi + 1):
            c = make_config(hidden, layers, vocab, ff=8)
            base = count_params({**c, "intermediate_size": 0})
            ff = round((target - base) / (3 * hidden * layers) / 8) * 8
            ff = max(2 * hidden, min(5 * hidden, ff))
            c["intermediate_size"] = ff = math.ceil(ff / 8) * 8
            error = abs(count_params(c) - target) / target
            shape = (abs(math.log(layers / ideal_layers))
                     + abs(math.log(ff / (hidden * 8 / 3))))
            score = error * 100 + shape
            if score < best_score:
                best, best_score = c, score
    if best is None:
        sys.exit(f"Target too small for vocab {vocab}. Use a smaller --vocab.")
    return best


# --------------------------------------------------------------- tensors ----

def tensor_plan(c):
    """Yield (name, shape, std). std=None means fill with ones (norm layers)."""
    d, v, ff = c["hidden_size"], c["vocab_size"], c["intermediate_size"]
    attn = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    std = 0.02
    out_std = std / math.sqrt(2 * c["num_hidden_layers"])

    yield "model.embed_tokens.weight", (v, d), std
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        yield p + "self_attn.q_proj.weight", (attn, d), std
        yield p + "self_attn.k_proj.weight", (kv, d), std
        yield p + "self_attn.v_proj.weight", (kv, d), std
        yield p + "self_attn.o_proj.weight", (d, attn), out_std
        yield p + "mlp.gate_proj.weight", (ff, d), std
        yield p + "mlp.up_proj.weight", (ff, d), std
        yield p + "mlp.down_proj.weight", (d, ff), out_std
        yield p + "input_layernorm.weight", (d,), None
        yield p + "post_attention_layernorm.weight", (d,), None
    yield "model.norm.weight", (d,), None
    yield "lm_head.weight", (v, d), std


def to_dtype(x, dtype):
    if dtype == "f32":
        return x
    if dtype == "f16":
        return x.astype(np.float16)
    bits = x.view(np.uint32)                       # bf16: round to nearest even
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def write_tensor(f, n, std, rng, dtype):
    for start in range(0, n, CHUNK):
        m = min(CHUNK, n - start)
        if std is None:
            x = np.ones(m, dtype=np.float32)
        else:
            x = rng.standard_normal(m, dtype=np.float32) * np.float32(std)
        f.write(to_dtype(x, dtype).tobytes())


def split_shards(plan, width, limit):
    shards, current, size = [], [], 0
    for index, (name, shape, std) in enumerate(plan):
        nbytes = math.prod(shape) * width
        if current and size + nbytes > limit:
            shards.append(current)
            current, size = [], 0
        current.append((index, name, shape, std, nbytes))
        size += nbytes
    shards.append(current)
    return shards


def write_shard(path, tensors, seed, dtype):
    st_dtype = DTYPES[dtype][0]
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for _, name, shape, _, nbytes in tensors:
        header[name] = {"dtype": st_dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for index, _, shape, std, _ in tensors:
            # one RNG per tensor: same seed gives the same model for any shard size
            rng = np.random.default_rng([seed, index])
            write_tensor(f, math.prod(shape), std, rng, dtype)


# ----------------------------------------------------------- extra files ----

def byte_level_alphabet():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = [], 0
    for b in range(256):
        if b in keep:
            chars.append(chr(b))
        else:
            chars.append(chr(256 + extra))
            extra += 1
    return chars


def write_tokenizer(out):
    """A minimal byte tokenizer so the model can be run on real text."""
    vocab = {ch: i for i, ch in enumerate(byte_level_alphabet())}
    specials = ["<pad>", "<s>", "</s>"]
    byte_level = {"type": "ByteLevel", "add_prefix_space": False,
                  "trim_offsets": False, "use_regex": False}
    tok = {"version": "1.0", "truncation": None, "padding": None,
           "added_tokens": [{"id": 256 + i, "content": s, "single_word": False,
                             "lstrip": False, "rstrip": False,
                             "normalized": False, "special": True}
                            for i, s in enumerate(specials)],
           "normalizer": None, "pre_tokenizer": byte_level,
           "post_processor": None, "decoder": byte_level,
           "model": {"type": "BPE", "vocab": vocab, "merges": []}}
    (out / "tokenizer.json").write_text(json.dumps(tok))
    (out / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "<pad>",
         "bos_token": "<s>", "eos_token": "</s>"}, indent=2))


def write_config(out, c, dtype, context):
    full = {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
            **c, "max_position_embeddings": context, "hidden_act": "silu",
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "attention_bias": False, "mlp_bias": False,
            "tie_word_embeddings": False, "torch_dtype": DTYPES[dtype][2],
            "pad_token_id": 256, "bos_token_id": 257, "eos_token_id": 258}
    (out / "config.json").write_text(json.dumps(full, indent=2))


# ------------------------------------------------------------------ main ----

def main():
    ap = argparse.ArgumentParser(description="RandomEvolve: random LLM generator")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--params", help="target parameter count: 500K, 20M, 7B")
    how.add_argument("--size", help="target weight size on disk: 100MB, 4GB")
    ap.add_argument("--layers", type=int, help="manual mode (with --hidden)")
    ap.add_argument("--hidden", type=int, help="manual mode (with --layers)")
    ap.add_argument("--heads", type=int, help="manual mode, optional")
    ap.add_argument("--vocab", type=int, help="default: 259 below 50M, else 32000")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--dtype", choices=DTYPES, default="f32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="2GB", help="max size per weight file")
    ap.add_argument("--out", default="random_model")
    ap.add_argument("--dry-run", action="store_true", help="show the plan only")
    ap.add_argument("--force", action="store_true", help="write into a non-empty folder")
    args = ap.parse_args()

    width = DTYPES[args.dtype][1]
    manual = args.layers is not None or args.hidden is not None
    if manual:
        if not (args.layers and args.hidden) or args.params or args.size:
            ap.error("manual mode needs --layers and --hidden, without --params/--size")
        c = make_config(args.hidden, args.layers, args.vocab or 32000, heads=args.heads)
        target = None
    else:
        if not (args.params or args.size):
            ap.error("give --params, --size, or --layers with --hidden")
        target = (parse_params(args.params) if args.params
                  else parse_bytes(args.size) // width)
        vocab = args.vocab or (BYTE_VOCAB if target < 50e6 else 32000)
        c = solve_config(target, vocab)

    total = count_params(c)
    print(f"layers={c['num_hidden_layers']}  hidden={c['hidden_size']}  "
          f"heads={c['num_attention_heads']} (kv {c['num_key_value_heads']})  "
          f"ff={c['intermediate_size']}  vocab={c['vocab_size']}")
    print(f"parameters: {total:,}   weights: {total * width / 1e9:.3f} GB ({args.dtype})")
    if target:
        miss = (total - target) / target * 100
        print(f"difference from target: {miss:+.2f}%")
        if abs(miss) > 5:
            print("WARNING: could not get close. Try a different --vocab.")
    if args.dry_run:
        return

    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.force:
        sys.exit(f"{out} is not empty. Pick another --out or pass --force.")
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if total * width * 1.01 > free:
        sys.exit(f"Not enough disk space: {free / 1e9:.1f} GB free.")

    shards = split_shards(tensor_plan(c), width, parse_bytes(args.shard))
    weight_map = {}
    for i, tensors in enumerate(shards, 1):
        fname = ("model.safetensors" if len(shards) == 1
                 else f"model-{i:05d}-of-{len(shards):05d}.safetensors")
        print(f"writing {fname} ...", flush=True)
        write_shard(out / fname, tensors, args.seed, args.dtype)
        weight_map.update({t[1]: fname for t in tensors})
    if len(shards) > 1:
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total * width},
             "weight_map": weight_map}, indent=2))

    write_config(out, c, args.dtype, args.context)
    if c["vocab_size"] >= BYTE_VOCAB:
        write_tokenizer(out)
    print(f"done: {out.resolve()}")


if __name__ == "__main__":
    main()
