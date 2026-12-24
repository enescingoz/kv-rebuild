"""Build a losslessly packed full-attention prefix one segment and one KV head at a time.

Each 512-row projection uses the stock shape and absolute RoPE offset. Attend to
every earlier position, including all previously sealed segments. Extrapolation
is explicit. Do not use state files or caches from untrusted sources.
"""

import argparse
import gc
import json
import os
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N, save_progress
from cone import Tape
from dense_heads import GROUP, project
from dense_reference import BLOCK, CONTEXT, digest, identity, measure, prepare
from footprint import peak_bytes
from native import DEFAULT_MODEL, LAYERS
from packed_archive import FORMAT, HEAD_ROW, PackedArchive, segment_path, write_segment
from staged_dense import HIDDEN, decoder, embed_all, head, load_rows, save_rows
from unified_head import UnifiedHead


def layer_pass(block, chunks, archive, scratch, index, directory, native_length):
    """Only the incoming hidden rows, half the attention output and one head stay live."""
    before = archive.size
    end = before + len(chunks) * BLOCK
    checks = [sha256(), sha256()]
    native_checks = [sha256(), sha256()]
    partial = []
    records = {}
    start = perf_counter()
    for h in (0, 1):
        if before:
            scratch.load(archive, index, h, before)
        else:
            scratch.start(h)
        a = block.self_attn
        for j, x in enumerate(chunks):
            cache = SimpleNamespace(offset=before + j * BLOCK, tail=None)
            q = project(block, x, cache)
            y = scratch.append(q[:, h * GROUP : (h + 1) * GROUP], a.scale, cache.tail)
            if h == 0:
                partial.append(y)
            else:
                joined = (
                    mx.concatenate([partial[j], y], axis=1)
                    .transpose(0, 2, 1, 3)
                    .reshape(x.shape)
                )
                residual = x + a.o_proj(joined)
                result = residual + block.mlp(block.post_attention_layernorm(residual))
                mx.eval(result)
                partial[j] = None
                chunks[j] = result
            if (j + 1) % 64 == 0:
                print(
                    "progress",
                    index + 1,
                    h,
                    before + (j + 1) * BLOCK,
                    round(perf_counter() - start, 1),
                    flush=True,
                )
        if scratch.available != end:
            raise ValueError("Incorrect causal prefix length")
        for t, key in enumerate(("k", "v")):
            buf = scratch.buffers[t][: end * HEAD_ROW]
            checks[t].update(buf)
            if before < native_length <= end:
                native_checks[t].update(buf[: native_length * HEAD_ROW])
            path = segment_path(directory, before, index, h, key)
            records[f"{h}{key}"] = write_segment(path, buf[before * HEAD_ROW :])
    record = {
        "seconds": perf_counter() - start,
        "kv_sha256": [s.hexdigest() for s in checks],
    }
    if before < native_length <= end:
        record["stock_sha256"] = [s.hexdigest() for s in native_checks]
    return records, record


def check_reference(ref, info, ids):
    stock = ref["identity"]
    n = stock["tokens"]
    if (
        not 0 < n <= CONTEXT
        or n % BLOCK
        or n > len(ids)
        or sha256(ids[:n].tobytes()).hexdigest() != stock["input_sha256"]
        or any(
            info[k] != stock[k]
            for k in ("weights_sha256", "config_sha256", "block", "mlx", "mlx_lm")
        )
        or len(ref["layer_sha256"]) != LAYERS
        or len(ref["blocks"]) != n // BLOCK
    ):
        raise ValueError("Invalid native reference, model, input or runtime")
    return n


def final_outputs(path, chunks, start, stock):
    output = head(path)
    count = 0
    for j, x in enumerate(chunks):
        i = start // BLOCK + j
        if i < len(stock["blocks"]) or j == len(chunks) - 1:
            last = measure(output, output.norm(x))
            if i < len(stock["blocks"]):
                if last != stock["blocks"][i]:
                    raise ValueError(f"Hidden or logits mismatch at block {i}")
                count += 1
    return last, count


def validate_partial(root, part):
    for i, files in enumerate(part["layers"]):
        for h in (0, 1):
            for k in ("k", "v"):
                meta = files[f"{h}{k}"]
                p = segment_path(root, part["start"], i, h, k)
                if p.stat().st_size != meta["bytes"] or digest(p) != meta["sha256"]:
                    raise ValueError("Partial layer checksum mismatch")


def hidden_file(root, start, depth):
    return root / f"stage-{start}-{depth}.bf16"


def layer_checkpoint(root, state, chunks, previous):
    """Commit the new state first. An interrupted write never replaces its input."""
    part = state["current"]
    depth = len(part["layers"])
    start = part["start"]
    dest = hidden_file(root, start, depth)
    tmp = root / "intermediate.bf16"
    tmp.unlink(missing_ok=True)
    part["hidden_sha256"] = save_rows(tmp, chunks)
    part["results"][-1]["hidden_sha256"] = part["hidden_sha256"]
    tmp.replace(dest)
    # A force-terminated process may never produce its external time report.
    # Attach a high-water mark only to the layer this process just saved.
    peak = peak_bytes()
    if peak is not None:
        part["results"][-1]["process_peak_through_checkpoint"] = peak
    save_progress(root / "progress.json", state)
    if previous:
        hidden_file(root, start, previous).unlink(missing_ok=True)


def next_segment(args, state, archive, ids, stock, *, max_layers=None):
    """Return a sealed segment, or None after a requested mid-segment stop."""
    if max_layers is not None and max_layers <= 0:
        raise ValueError("Expected a positive layer budget")
    root = args.directory
    start = archive.size
    end = min(start + args.segment, len(ids))
    rows = end - start
    current = state.setdefault(
        "current", {"start": start, "rows": rows, "layers": [], "results": []}
    )
    depth = len(current["layers"])
    if (
        current["start"] != start
        or current["rows"] != rows
        or len(current["results"]) != depth
        or depth > LAYERS
    ):
        raise ValueError("Checkpoint geometry changed")
    validate_partial(root, current)
    if depth:
        saved = hidden_file(root, start, depth)
        if digest(saved) != current["hidden_sha256"]:
            raise ValueError("Corrupt hidden-state checkpoint")
        chunks = load_rows(saved, rows)
    else:
        chunks = embed_all(args.model, ids[start:end])
    scratch = UnifiedHead(end)
    n = stock["identity"]["tokens"]
    stop = LAYERS if max_layers is None else min(LAYERS, depth + max_layers)
    for i in range(depth, stop):
        if (
            shutil.disk_usage(root).free
            < args.reserve_gb * 10**9 + rows * (HIDDEN * 2 + 1024) + 2**22
        ):
            raise OSError("Disk reserve reached. Resume after more space is available")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            files, record = layer_pass(
                decoder(args.model, i), chunks, archive, scratch, i, Path(temp), n
            )
            if start < n <= end and record["stock_sha256"] != stock["layer_sha256"][i]:
                raise ValueError(f"Stock KV mismatch in layer {i}")
            for f in Path(temp).iterdir():
                f.replace(root / f.name)
        current["layers"].append(files)
        if "producer" in state:
            record["producer_sha256"] = state["producer"]["sha256"]
        current["results"].append(record)
        checkpoint = i + 1 == stop or (i + 1) % args.checkpoint_layers == 0
        if checkpoint:
            layer_checkpoint(root, state, chunks, depth)
            depth = i + 1
        print(
            "committed" if checkpoint else "computed",
            end,
            i + 1,
            round(record["seconds"], 2),
            mx.get_peak_memory(),
            flush=True,
        )
    del scratch
    mx.clear_cache()
    if stop < LAYERS:
        return None
    last, count = final_outputs(args.model, chunks, start, stock)
    seal = {k: current[k] for k in ("start", "rows", "layers")}
    state["segments"].append(seal)
    state["reports"].append(
        {"end": end, "layers": current["results"], "last": last, "stock_blocks": count}
    )
    del state["current"]
    save_progress(root / "progress.json", state)
    hidden_file(root, start, LAYERS).unlink(missing_ok=True)
    return seal


def implementation():
    """Fingerprint the local numerical path without publishing environment values."""
    names = (
        "segmented_dense.py",
        "dense_heads.py",
        "dense_reference.py",
        "staged_dense.py",
        "unified_head.py",
        "packed_archive.py",
        "packed_kv.py",
        "bf16_codec.c",
        "native.py",
        "cone.py",
    )
    return {
        "sources": {name: digest(Path(__file__).with_name(name)) for name in names},
        "overrides": {
            k: sha256(v.encode()).hexdigest()
            for k, v in os.environ.items()
            if k.startswith("MLX_SDPA_")
            or k in ("MLX_METAL_GPU_ARCH", "MLX_METAL_RUNTIME_COMPILE")
        },
    }


def bind_producer(state):
    """Leave legacy steps unattributed. Never silently change a pinned producer."""
    source = implementation()
    tag = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    layers = [layer for r in state["reports"] for layer in r["layers"]]
    layers.extend(state.get("current", {}).get("results", []))
    first = next(
        (j for j, r in enumerate(layers) if "producer_sha256" in r), len(layers)
    )
    expect = {"implementation": source, "sha256": tag, "legacy_layer_steps": first}
    if (
        state.get("producer", expect) != expect
        or ("producer" not in state and first != len(layers))
        or any(r.get("producer_sha256") != tag for r in layers[first:])
    ):
        raise ValueError(
            "Checkpoint producer changed. Restore its code and MLX settings or start a fresh directory."
        )
    state["producer"] = expect


def initialize(args, info, tape):
    root = args.directory
    expected = {
        "identity": info,
        "reference_sha256": digest(args.native),
        "segment": args.segment,
        "format": FORMAT,
    }
    if root.exists():
        if not args.resume:
            raise FileExistsError(root)
        state = json.loads((root / "progress.json").read_bytes())
        if (
            any(state[k] != v for k, v in expected.items())
            or digest(root / "history.qbc") != info["tape_sha256"]
        ):
            raise ValueError("Model, token history or settings differ")
        if len(state["reports"]) != len(state["segments"]):
            raise ValueError("Missing segment report")
    else:
        root.mkdir(mode=0o700)
        (root / "history.qbc").write_bytes(tape.data)
        state = {**expected, "segments": [], "reports": []}
    bind_producer(state)
    if not args.resume or not (root / "progress.json").exists():
        save_progress(root / "progress.json", state)
    return state


def run(args):
    mx.set_cache_limit(8 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, args.tokens, args.ids)
    info = identity(args.model, tape, ids)
    stock = json.loads(args.native.read_bytes())
    n = check_reference(stock, info, ids)

    if args.through < n:
        raise ValueError("Run through the native reference before exporting")
    state = initialize(args, info, tape)
    root = args.directory
    # Keep a list separate from the journal until a whole segment has been sealed.
    store = PackedArchive(root, None, list(state["segments"]))
    if store.size > args.through:
        raise ValueError("Invalid length")
    resume_at = store.size
    started = perf_counter()
    remaining = getattr(args, "layer_budget", None)
    while store.size < args.through:
        if remaining == 0:
            return None
        gc.collect()
        mx.clear_cache()
        previous = len(state.get("current", {}).get("layers", []))
        part = next_segment(args, state, store, ids, stock, max_layers=remaining)
        if part is None:
            return None
        if remaining is not None:
            remaining -= LAYERS - previous
        store.segments.append(part)
        store.size += part["rows"]
        store.packed_bytes += sum(
            item["bytes"] for files in part["layers"] for item in files.values()
        )
    if sum(r["stock_blocks"] for r in state["reports"]) != n // BLOCK:
        raise ValueError("Incomplete stock block comparison")
    if store.size != args.through:
        raise ValueError("Incomplete build")
    if store.size < len(ids):
        ids = ids[: store.size]
        prefix = Tape.build([ids])
        info = identity(args.model, prefix, ids)
    manifest = {"format": FORMAT, "identity": info, "segments": state["segments"]}
    save_progress(root / "packed.json", manifest)
    return {
        "identity": info,
        "tokens_verified": len(ids),
        "target_tokens": args.tokens,
        "checkpoint_layers": args.checkpoint_layers,
        "reference_sha256": state["reference_sha256"],
        "native_checked": n,
        "extrapolated": len(ids) > CONTEXT,
        "segment": args.segment,
        "resumed_after": resume_at,
        "segments": state["reports"],
        "producer": state["producer"],
        "packed_bytes": store.packed_bytes,
        "manifest_sha256": digest(root / "packed.json"),
        "manifest_bytes": (root / "packed.json").stat().st_size,
        "last_process_s": perf_counter() - started,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "native", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokens", type=int, default=CONTEXT)
    p.add_argument(
        "--ids",
        type=Path,
        help="Use the first --tokens IDs of a private uint32 little-endian file",
    )
    p.add_argument("--segment", type=int, default=CONTEXT)
    p.add_argument(
        "--reserve-gb", type=int, default=20, help="Leave this much free disk space"
    )
    p.add_argument(
        "--through",
        type=int,
        help="Stop after sealing this many tokens. Resume later under the same target.",
    )
    p.add_argument(
        "--checkpoint-layers",
        type=int,
        default=1,
        help="Save hidden rows every N layers and at segment boundaries",
    )
    p.add_argument(
        "--layer-budget",
        type=int,
        help="Compute up to this many new segment layers, checkpoint and exit. "
        "Only write the final report once --through is reached.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.through is None:
        a.through = a.tokens
    if (
        (a.layer_budget is not None and a.layer_budget <= 0)
        or a.segment < BLOCK
        or not 1 <= a.checkpoint_layers <= LAYERS
        or not 0 < a.through <= a.tokens
        or (a.through != a.tokens and a.through % a.segment)
    ):
        p.error("Invalid checkpoint interval or stopping position")
    if (
        not BLOCK <= a.segment <= CONTEXT
        or a.segment % BLOCK
        or not BLOCK <= a.tokens <= N
        or a.tokens % BLOCK
        or a.reserve_gb < 0
        or (a.tokens > CONTEXT and not a.extrapolate)
    ):
        p.error(
            "Use 512-row blocks, up to 131072 per segment. Beyond 131072 use --extrapolate."
        )
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose a fresh output path")
    report = run(a)
    if report is None:
        print(
            "Layer budget reached. Checkpoint saved. Repeat with --resume to continue."
        )
        return
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
