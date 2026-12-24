"""Check a packed prompt with a two-head stock decoder and a one-head reader.

Both implementations share the archived prefix. Only the native reference is
independent of archive construction. Longer checks test consistency on reopen.
"""

import argparse
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_archive import ForkLayer, verify_scores
from dense_batch import LayerView
from dense_heads import split_step
from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, measure, raw
from experiment import encode
from native import BYTES_PER_POSITION, DEFAULT_MODEL, LAYERS, load_model
from packed_archive import (
    HEAD_ROW,
    MappedArchive,
    PackedArchive,
    ParallelArchive,
    UncachedArchive,
)
from prefetch_head import PrefetchHead
from staged_dense import decoder, head
from unified_head import UnifiedHead


class FullWidth:
    """Stock attention callback. Only new rows are cached between decoder calls."""

    def __init__(self, prefix):
        self.prefix = self.offset = prefix
        self.suffix = []

    def update_and_fetch(self, k, v):
        self.suffix.append((raw(k).copy(), raw(v).copy()))
        self.offset += k.shape[2]
        if self.offset != self.workspace[0].shape[2]:
            raise ValueError("Incorrect decoder offset")
        for h in range(2):
            for t, key in enumerate(("k", "v")):
                buf = memoryview(self.workspace[t]).cast("B")
                start = h * self.offset * HEAD_ROW
                stop = start + self.prefix * HEAD_ROW
                self.archive.read_head_into(self.layer, h, key, buf[start:stop])
                for pair in self.suffix:
                    data = pair[t][:, h : h + 1].tobytes()
                    buf[stop : stop + len(data)] = data
                    stop += len(data)
        return tuple(x.view(mx.bfloat16) for x in self.workspace)


def wide_step(model, archive, caches, ids):
    """Load both KV heads together and call the original TransformerBlock."""
    h = head(model).embed_tokens(mx.array(ids, dtype=mx.int32)[None])
    mx.eval(h)
    mx.clear_cache()
    size = caches[0].offset + len(ids)
    work = [mx.zeros((1, 2, size, 128), dtype=mx.uint16) for _ in range(2)]
    mx.eval(work)
    for i, c in enumerate(caches):
        c.archive, c.layer, c.workspace = archive, i, work
        block = decoder(model, i)
        h = block(h, mask="causal" if len(ids) > 1 else None, cache=c)
        mx.eval(h)
        mx.synchronize()
        del c.workspace, block
    del work
    mx.clear_cache()
    output = head(model)
    return measure(output, output.norm(h))


def predict(model, archive, prefix, ids, steps, wide, resident=None, *, prefetch=False):
    if not ids or not 0 < prefix <= archive.size or not 0 < steps <= 64:
        raise ValueError("Invalid prefix or continuation")
    before = archive.bytes_read, archive.packed_read
    start = perf_counter()
    workspace = nullcontext()
    if wide:
        if prefetch:
            raise ValueError("Prefetch requires the split reader")
        caches = [FullWidth(prefix) for _ in range(LAYERS)]
    else:
        output = head(model) if resident is None else resident
        view = LayerView(archive, prefix)
        caches = [ForkLayer(view, i, prefix) for i in range(LAYERS)]
        capacity = prefix + len(ids) + steps - 1
        workspace = (
            PrefetchHead(capacity, keys_only=prefetch == "keys")
            if prefetch
            else nullcontext(UnifiedHead(capacity))
        )
    scores = []
    times = []
    with workspace as scratch:
        for _ in range(steps):
            if wide:
                item = wide_step(model, archive, caches, ids)
            else:
                item = split_step(
                    model,
                    output,
                    view,
                    [caches],
                    [ids],
                    scratch=scratch,
                    layers=None if resident is None else resident.layers,
                )[0]
            scores.append(item)
            times.append(perf_counter() - start)
            ids = [item["token"]]
    count = archive.bytes_read - before[0]
    if count != prefix * steps * BYTES_PER_POSITION:
        raise ValueError("Unexpected prefix read volume")
    return {
        "prefix": prefix,
        "scores": scores,
        "first_s": times[0],
        "seconds": times[-1],
        "packed_bytes_read": archive.packed_read - before[1],
        "read_bytes": count,
    }


def open_archive(args, pool=None):
    mx.set_cache_limit(8 << 20)
    start = perf_counter()
    tape = Tape((args.directory / "history.qbc").read_bytes())
    report = json.loads(args.build.read_bytes())
    if report["target_tokens"] != tape.size:
        raise ValueError("Wrong history length")
    tokens = tape.read(0, report["tokens_verified"])
    if len(tokens) < tape.size:
        tape = Tape.build([tokens])
    info = identity(args.model, tape, tokens)
    if (
        report["identity"] != info
        or report["tokens_verified"] != tape.size
        or tape.size > N
    ):
        raise ValueError("Build and history differ")
    if tape.size > CONTEXT and not args.extrapolate:
        raise ValueError("This history requires explicit extrapolation")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if digest(args.directory / "packed.json") != report["manifest_sha256"]:
        raise ValueError("Manifest differs from build")
    if args.prefetch and args.prefetch != "keys" and tape.size > 16 * CONTEXT:
        raise ValueError("Prefetch uses two full heads. Limit this experiment to 2M.")
    if args.resident and tape.size > 4 * CONTEXT:
        raise ValueError("Stage decoder weights beyond the tested resident range")
    resident = load_model(args.model)[0] if args.resident else None
    loader = MappedArchive if args.mapped else ParallelArchive
    if args.uncached:
        loader = UncachedArchive
    archive = (
        PackedArchive(args.directory, info)
        if pool is None
        else loader(args.directory, info, pool)
    )
    opened = perf_counter() - start
    return report, tokens, tok, info, archive, resident, opened


def query(args, pool=None):
    report, tokens, tok, info, archive, resident, opened = open_archive(args, pool)
    end = archive.size - BLOCK
    if end <= 0:
        raise ValueError("Need at least two full blocks")
    suffix = predict(
        args.model,
        archive,
        end,
        tokens[end:].tolist(),
        1,
        args.wide,
        resident,
        prefetch=args.prefetch,
    )
    if suffix["scores"][0] != report["segments"][-1]["last"]:
        raise ValueError("Last block differs after reopening")
    if args.after:
        end = archive.size
    prompts = [args.prompt] if args.prompt is not None else QUESTIONS
    rows = []
    for j, text in enumerate(prompts):
        gc.collect()
        mx.clear_cache()
        ids = encode(tok, text)
        width = len(ids) + args.steps - 1
        if width > BLOCK:
            raise ValueError("Use at most 512 new positions per branch")
        if end + width > CONTEXT and not args.extrapolate:
            raise ValueError(
                "Appending beyond the configured limit needs --extrapolate"
            )
        row = predict(
            args.model,
            archive,
            end,
            ids,
            args.steps,
            args.wide,
            resident,
            prefetch=args.prefetch,
        )
        row.update(question=j, input_tokens=len(ids))
        rows.append(row)
        print(j, round(row["first_s"], 2), round(row["seconds"], 2), flush=True)
    output = {
        "identity": info,
        "method": "full_width" if args.wide else "split",
        "build_sha256": digest(args.build),
        "open_s": opened,
        "suffix": suffix,
        "branches": rows,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }
    if args.prefetch:
        output["prefetch"] = True
        output["prefetch_keys_only"] = args.prefetch == "keys"
    if args.resident:
        output["resident"] = True
    if pool is not None:
        output["parallel"] = True
        if args.mapped:
            output["mapped_workers"] = 4
        if args.uncached:
            output["uncached_workers"] = 4
    if args.after:
        output["after_all_tokens"] = True
        output["extrapolated"] = any(
            end + b["input_tokens"] + args.steps - 1 > CONTEXT for b in rows
        )
    if args.reference:
        ref = json.loads(args.reference.read_bytes())
        if ref["identity"] != info or args.prompt is not None:
            raise ValueError("Use the same original prompt and archived tokens")
        expected = [b for b in ref["branches"] if b["prefix"] == end]
        for candidate, goal in zip(rows, expected, strict=True):
            if (
                candidate["question"] != goal["question"]
                or candidate["scores"] != goal["scores"]
            ):
                raise ValueError("Different hidden states, scores or token IDs")
            candidate["verification"] = verify_scores(
                candidate["scores"], goal["scores"]
            )
        output["reference_sha256"] = digest(args.reference)
        output["reference_method"] = ref["method"]
    if args.prompt is not None:
        print(tok.decode([s["token"] for s in rows[0]["scores"]]))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for key in ("directory", "build", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--wide", action="store_true")
    ahead = p.add_mutually_exclusive_group()
    ahead.add_argument(
        "--prefetch-keys",
        dest="prefetch",
        action="store_const",
        const="keys",
        help="Read ahead one K buffer and reuse the current V buffer after attention",
    )
    ahead.add_argument(
        "--prefetch",
        action="store_const",
        const="pair",
        help="Read the next head during attention using two scratch buffers",
    )
    p.add_argument(
        "--uncached",
        action="store_true",
        help="Four concurrent reads with macOS F_NOCACHE",
    )
    p.add_argument(
        "--mapped",
        action="store_true",
        help="Decode immutable local segments with four workers",
    )
    p.add_argument("--resident", action="store_true", help="Keep model weights loaded")
    p.add_argument(
        "--parallel", action="store_true", help="Decode keys and values concurrently"
    )
    p.add_argument(
        "--after",
        action="store_true",
        help="Append prompts after every input ID instead of replacing the last block",
    )
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--prompt")
    a = p.parse_args()
    if (
        a.out.exists()
        or not a.out.parent.is_dir()
        or (a.prompt is not None and a.reference)
    ):
        p.error("Use a fresh path and compare only fixed benchmark prompts")
    if a.mapped and a.uncached:
        p.error("Choose one file reader")
    if a.mapped or a.uncached:
        a.parallel = True
    if a.wide and (a.resident or a.parallel or a.prefetch):
        p.error(
            "Resident weights, prefetch and parallel loading require the split reader"
        )
    if a.parallel:
        with ThreadPoolExecutor(4 if a.mapped or a.uncached else 1) as pool:
            result = query(a, pool)
    else:
        result = query(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
