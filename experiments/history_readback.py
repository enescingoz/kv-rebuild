"""Reopen a packed build once on CPU. Check prefix and append-only KV separately."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from cone import Tape
from dense_reference import BLOCK, CONTEXT, digest
from first_layer import SIZES
from native import BYTES_PER_POSITION, LAYERS
from packed_archive import FORMAT, HEAD_ROW, segment_path
from packed_kv import read_head
from prefix_audit import control_hashes


def data(path):
    return json.loads(path.read_bytes())


def prefix(info, ids, n):
    if not 0 < n <= len(ids) or n % BLOCK:
        raise ValueError("Bad prefix size")
    tape = Tape.build([ids[:n]])
    return {
        **info,
        "tokens": n,
        "input_sha256": sha256(ids[:n].tobytes()).hexdigest(),
        "tape_sha256": sha256(tape.data).hexdigest(),
        "tape_bytes": len(tape.data),
        "kv_bytes": n * BYTES_PER_POSITION,
    }


def stage(path, info, ids, native):
    ref = data(path)
    n = ref["identity"]["tokens"]
    if (
        ref.get("method")
        or ref["reference_sha256"] != digest(native)
        or n < CONTEXT
        or n % CONTEXT
        or ref["extrapolated"] != (n > CONTEXT)
        or set(ref["suffix_blocks"]) != {str(i) for i in range(CONTEXT, n + 1, CONTEXT)}
    ):
        raise ValueError("Bad staged reference")
    hashes = control_hashes(ref, prefix(info, ids, n), None)
    return ref, hashes


def extension(base, path, info, ids, native):
    parent, _ = stage(base, info, ids, native)
    ref = data(path)
    start = parent["identity"]["tokens"]
    stop = ref["extended_tokens"]
    if (
        ref["base_identity"] != parent["identity"]
        or ref["appended"]["parent_sha256"] != digest(base)
        or not start < stop <= start + CONTEXT
        or ref["appended"]["tokens"] != stop - start
        or ref["appended"]["input_sha256"]
        != sha256(ids[start:stop].tobytes()).hexdigest()
        or ref["extended_tape_sha256"] != prefix(info, ids, stop)["tape_sha256"]
        or ref["append_kv_bytes"] != (stop - start) * BYTES_PER_POSITION
        or ref["overlap_end"] != parent["suffix_blocks"][str(start)]
        or not ref["overlap_prediction_exact"]
        or not ref["reopened_exact"]
        or ref["reopened"] != ref["suffix"]
        or len(ref["layers"]) != LAYERS
        or not all(x["overlap_exact"] for x in ref["layers"])
    ):
        raise ValueError("Bad extension or parent")
    return start, stop, [x["kv_sha256"] for x in ref["layers"]]


def read_part(root, part, layer, head, key):
    meta = part["layers"][layer][str(head) + key]
    path = segment_path(root, part["start"], layer, head, key)
    packed = path.read_bytes()
    if len(packed) != meta["bytes"] or sha256(packed).hexdigest() != meta["sha256"]:
        raise ValueError("File differs from manifest")

    buf = bytearray(part["rows"] * HEAD_ROW)
    if read_head(BytesIO(packed), len(buf), buf) != len(packed):
        raise ValueError("Trailing data")
    return buf


def check_tensor(parts, fetch, expected, append):
    """Hash head 0 once, copy its running state, then extend each state with head 1."""
    contexts = []
    first = sha256()
    extra = sha256()
    for part in parts:
        buf = fetch(part, 0)
        first.update(buf)
        contexts.append(first.copy())
        if append and append[0] == part["start"]:
            extra.update(memoryview(buf)[: (append[1] - append[0]) * HEAD_ROW])
    for j, part in enumerate(parts):
        buf = fetch(part, 1)
        for h in contexts[j:]:
            h.update(buf)
        if append and append[0] == part["start"]:
            extra.update(memoryview(buf)[: (append[1] - append[0]) * HEAD_ROW])
    if [h.hexdigest() for h in contexts] != expected:
        raise ValueError("Cumulative KV mismatch")
    if append and extra.hexdigest() != append[2]:
        raise ValueError("Appended KV mismatch")


def run(a):
    start = perf_counter()
    files = {k: getattr(a, k) for k in FILES}
    files.update(
        script=Path(__file__),
        manifest=a.directory / "packed.json",
        tape=a.directory / "history.qbc",
    )
    for name in ("packed_kv.py", "bf16_codec.c", "cone.py", "prefix_audit.py"):
        files[name] = Path(__file__).with_name(name)
    before = {k: digest(v) for k, v in files.items()}
    build = data(a.build)
    info = build["identity"]
    manifest = a.directory / "packed.json"
    packed = data(manifest)
    tape = Tape((a.directory / "history.qbc").read_bytes())
    ids = tape.read(0, tape.size)
    n = info["tokens"]
    native = data(a.native)
    parts = packed["segments"]
    segments = build["segments"]
    if (
        packed["format"] != FORMAT
        or packed["identity"] != info
        or digest(manifest) != build["manifest_sha256"]
        or info != prefix(info, ids, n)
        or tape.size != build["target_tokens"]
        or n != build["tokens_verified"]
        or info["block"] != BLOCK
        or info["qwen_context"] != CONTEXT
        or build["segment"] != CONTEXT
        or n % CONTEXT
        or build["native_checked"] != CONTEXT
        or build["reference_sha256"] != digest(a.native)
        or native["method"] != "stock_mlx_lm"
        or native["identity"] != prefix(info, ids, CONTEXT)
        or len(parts) != len(segments)
        or len(parts) * CONTEXT != n
    ):
        raise ValueError("Wrong archive or run")

    def pairs(seg):
        return [r["kv_sha256"] for r in seg["layers"]]

    for i, (part, seg) in enumerate(zip(parts, segments, strict=True)):
        if (
            part["start"] != i * CONTEXT
            or part["rows"] != CONTEXT
            or seg["end"] != (i + 1) * CONTEXT
            or len(part["layers"]) != LAYERS
            or len(seg["layers"]) != LAYERS
        ):
            raise ValueError("Segment gap")
    if (
        pairs(segments[0]) != native["layer_sha256"]
        or segments[0]["last"] != native["blocks"][-1]
    ):
        raise ValueError("Stock KV mismatch")
    ref, wide = stage(a.staged, info, ids, a.native)
    bound = ref["identity"]["tokens"]
    ends = [s["end"] for s in segments if s["end"] <= bound]
    if any(
        s["last"] != ref["suffix_blocks"][str(s["end"])]
        for s in segments
        if s["end"] <= bound
    ):
        raise ValueError("Full-width boundary mismatch")
    if n >= bound and pairs(segments[bound // CONTEXT - 1]) != wide:
        raise ValueError("Staged whole-prefix mismatch")
    first = data(a.first)
    if (
        first["mode"] != "full"
        or not first["aligned"]
        or first["identity"] != prefix(info, ids, len(ids))
        or first["native_sha256"] != digest(a.native)
        or tuple(row["n"] for row in first["rows"]) != SIZES
        or first["identity"]["tape_bytes"] != len(tape.data)
        or before["tape"] != first["identity"]["tape_sha256"]
    ):
        raise ValueError("Wrong first-layer control")
    checked = []
    for r in first["rows"]:
        k = r["n"]
        if k <= n and k % CONTEXT == 0:
            if (
                r["heads_at_once"] != 2
                or r["kv_sha256"] != pairs(segments[k // CONTEXT - 1])[0]
            ):
                raise ValueError("First-layer mismatch")
            checked.append(k)
    lo, hi, new = extension(a.base, a.extension, info, ids, a.native)
    parent = data(a.base)
    if (
        hi > n
        or pairs(segments[lo // CONTEXT - 1])
        != [x["kv_sha256"] for x in parent["layers"]]
        or segments[lo // CONTEXT - 1]["last"] != data(a.extension)["overlap_end"]
    ):
        raise ValueError("Unmatched append base")
    if (
        hi % CONTEXT == 0
        and segments[hi // CONTEXT - 1]["last"] != data(a.extension)["suffix"]
    ):
        raise ValueError("Append endpoint mismatch")
    size = sum(
        x["bytes"] for part in parts for layer in part["layers"] for x in layer.values()
    )
    if size != build["packed_bytes"]:
        raise ValueError("Wrong archive size")
    for i in range(LAYERS):
        for t, key in enumerate(("k", "v")):

            def fetch(part, head, i=i, key=key):
                return read_part(a.directory, part, i, head, key)

            check_tensor(
                parts, fetch, [pairs(s)[i][t] for s in segments], (lo, hi, new[i][t])
            )
        print(i + 1, round(perf_counter() - start, 2), flush=True)
    if any(before[k] != digest(v) for k, v in files.items()):
        raise ValueError("Inputs changed during readback")
    return {
        "sha256": before,
        "archive_ids": len(ids),
        "verified_through": n,
        "packed_bytes": size,
        "decoded_bytes": n * BYTES_PER_POSITION,
        "layers": LAYERS,
        "cumulative_digests": len(segments) * LAYERS * 2,
        "stock_tokens": CONTEXT,
        "first_layer_prefixes": checked,
        "matched_block_ends": ends,
        "staged_full_prefix": bound if n >= bound else None,
        "append_only_range": [lo, hi],
        "append_only_bytes": (hi - lo) * BYTES_PER_POSITION,
        "seconds": perf_counter() - start,
    }


FILES = ("build", "native", "staged", "first", "base", "extension")
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (*FILES, "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Use a fresh output")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
