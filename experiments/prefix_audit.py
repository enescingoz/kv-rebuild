"""Verify several prompt lengths with one sequential read of independently matched KV.

Original decoder blocks run both heads together. For each layer we check its full
keys and values against a separate from-zero computation before reading them in
attention. Descending prefix lengths keep all shorter histories intact. Only
after every hidden and vocabulary digest agrees do we accept the supplied IDs.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from check_seek import N
from cone import Tape
from dense_reference import BLOCK, CONTEXT, digest, identity, measure, prepare
from full_reference import (
    branch_inputs,
    init_cache,
    pass_rows,
    settings,
    tensor_signature,
    verify_choices,
)
from native import DEFAULT_MODEL, LAYERS
from packed_archive import PackedArchive
from staged_dense import decoder, head


def control_hashes(ref, info, config):
    n = info["tokens"]
    if ref["identity"] != info or not 0 < n <= N or n % BLOCK:
        raise ValueError("Mismatched reference model, runtime or history")
    if ref.get("method") == "stock_layer_audit":
        if (
            not ref["passed"]
            or ref["context"] != config
            or ref["independently_computed_rows"] != n
            or ref["anchor_tokens"] != 0
            or ref["anchor_sha256"] is not None
        ):
            raise ValueError("Expected full-width computation from row zero")
        hashes = ref["layer_sha256"]
    elif (
        ref.get("method") is None
        and ref.get("native_blocks_exact") == CONTEXT // BLOCK
        and ref.get("kv_file_bytes") == info["kv_bytes"]
        and all(layer["native_prefix_verified"] for layer in ref["layers"])
    ):
        hashes = [layer["kv_sha256"] for layer in ref["layers"]]
    else:
        raise ValueError("Expected independent full-width reference")
    if len(hashes) != LAYERS or any(len(pair) != 2 for pair in hashes):
        raise ValueError("Incomplete reference")
    return hashes


def prefix_identity(info, ids, n):
    if not 0 < n <= info["tokens"] or n % BLOCK:
        raise ValueError("Outside audited range")
    if n == info["tokens"]:
        return info
    part = ids[:n]
    tape = Tape.build([part])
    if not np.array_equal(tape.read(0, n), part):
        raise ValueError("Prefix tape mismatch")
    return {
        **info,
        "tokens": n,
        "input_sha256": sha256(part.tobytes()).hexdigest(),
        "tape_sha256": sha256(tape.data).hexdigest(),
        "tape_bytes": len(tape.data),
        "kv_bytes": (info["kv_bytes"] // info["tokens"]) * n,
    }


def pinned_stage(ref, actual_digest, expected_digest, native, info, ids):
    """An older full-width build must have a caller-pinned report and a stock parent."""
    if not native or not expected_digest or actual_digest != expected_digest:
        raise ValueError("Pin the staged reference and provide its stock parent")
    payload = native.read_bytes()
    base = json.loads(payload)
    n = info["tokens"]
    if (
        ref.get("method") is not None
        or n < CONTEXT
        or n % CONTEXT
        or ref["extrapolated"] != (n > CONTEXT)
        or ref.get("resumed_layers") != 0
        or ref["reference_sha256"] != sha256(payload).hexdigest()
        or base["method"] != "stock_mlx_lm"
        or base["identity"] != prefix_identity(info, ids, CONTEXT)
        or len(base["blocks"]) != CONTEXT // BLOCK
        or len(base["layer_sha256"]) != LAYERS
        or set(ref["suffix_blocks"])
        != {str(end) for end in range(CONTEXT, n + 1, CONTEXT)}
        or ref["suffix_blocks"][str(CONTEXT)] != base["blocks"][-1]
    ):
        raise ValueError("Invalid full-width reference, endpoints or stock parent")
    return base


def staged_endpoints(ref, base, history, result):
    n = history["tokens_verified"]
    parts = history["segments"]
    if (
        history["segment"] != CONTEXT
        or n % CONTEXT
        or history["native_checked"] != CONTEXT
        or history["reference_sha256"] != ref["reference_sha256"]
        or history["extrapolated"] != (n > CONTEXT)
        or [p["end"] for p in parts] != list(range(CONTEXT, n + 1, CONTEXT))
        or parts[0]["stock_blocks"] != CONTEXT // BLOCK
        or [r["kv_sha256"] for r in parts[0]["layers"]] != base["layer_sha256"]
        or any(p["last"] != ref["suffix_blocks"][str(p["end"])] for p in parts)
        or result["suffix"]["prefix"] != n - BLOCK
        or result["suffix"]["scores"] != [parts[-1]["last"]]
    ):
        raise ValueError("Inconsistent history, endpoints or suffix replay")


def check_prefix(cache, n, expected):
    if not 0 < n <= cache.offset:
        raise ValueError("Check in descending order")
    cache.trim(cache.offset - n)
    if (
        cache.offset != n
        or [tensor_signature(x, n) for x in (cache.keys, cache.values)] != expected
    ):
        raise ValueError("Prefix digest mismatch")


def check_branches(block, cache, n, branches):
    for private in branches:
        if cache.offset != n:
            raise ValueError("Invalid starting position")
        added = sum(row.shape[1] for row in private)
        pass_rows(block, cache, private)
        if cache.offset != n + added:
            raise ValueError("Invalid ending position")
        cache.trim(added)
        if cache.offset != n:
            raise ValueError("Contamination across branches")


def run(a):
    start = perf_counter()
    mx.set_cache_limit(8 << 20)
    cfg = settings(a.model)
    payload = a.control.read_bytes()
    control_digest = sha256(payload).hexdigest()
    ref = json.loads(payload)
    n = ref["identity"]["tokens"]
    if not BLOCK <= n <= N or n % BLOCK or (n > CONTEXT and not a.extrapolate):
        raise ValueError("Check the control length and position settings")
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, n, a.ids)
    info = identity(a.model, tape, ids)
    hashes = control_hashes(ref, info, cfg)
    base = None
    if ref.get("method") is None:
        base = pinned_stage(ref, control_digest, a.control_sha256, a.native, info, ids)
    elif a.native or a.control_sha256 or a.preflight:
        raise ValueError("Staged options require a full-width staged reference")
    archive = Tape((a.directory / "history.qbc").read_bytes())
    if not np.array_equal(archive.read(0, n), ids):
        raise ValueError("Archived IDs differ from source")

    targets = {}
    for build, probe in a.pair:
        history = json.loads(build.read_bytes())
        result = json.loads(probe.read_bytes())
        length = history["tokens_verified"]
        prefix = prefix_identity(info, ids, length)
        if (
            length in targets
            or result["identity"] != prefix
            or history["identity"] != prefix
            or result["method"] != "split"
            or not result["after_all_tokens"]
            or history["segments"][-1]["end"] != length
            or result["build_sha256"] != digest(build)
            or (
                length == n
                and digest(a.directory / "packed.json") != history["manifest_sha256"]
            )
        ):
            raise ValueError("Expected a unique same-input candidate after all tokens")
        expected = [layer["kv_sha256"] for layer in history["segments"][-1]["layers"]]
        if len(expected) != LAYERS or (length == n and expected != hashes):
            raise ValueError("Wrong number of layers or wrong full-prefix digests")
        if base:
            staged_endpoints(ref, base, history, result)
        proposed = branch_inputs(tok, result["branches"], length, a.extrapolate)
        targets[length] = {
            "layers": expected,
            "candidate": result["branches"],
            "inputs": proposed,
            "build": digest(build),
            "probe": digest(probe),
        }
    if a.preflight:
        return {
            "method": "staged_input_preflight",
            "control_sha256": control_digest,
            "native_sha256": ref["reference_sha256"],
            "identity": info,
            "context": cfg,
            "archive_ids_checked": n,
            "model_predictions_checked": 0,
            "packed_kv_bytes_checked": 0,
            "pairs": [
                {
                    "tokens": k,
                    "endpoints": k // CONTEXT,
                    "build_sha256": v["build"],
                    "probe_sha256": v["probe"],
                }
                for k, v in sorted(targets.items())
            ],
            "elapsed_s": perf_counter() - start,
        }
    if n not in targets:
        raise ValueError("Include the longest prefix")
    store = PackedArchive(a.directory, info)
    if store.size != n:
        raise ValueError("Control and archive size differ")
    lengths = sorted(targets, reverse=True)
    embed = head(a.model).embed_tokens
    branches = {
        k: [
            [embed(mx.array(row, dtype=mx.int32)[None]) for row in seq]
            for seq in targets[k]["inputs"]
        ]
        for k in lengths
    }
    for group in branches.values():
        mx.eval(group)
    del embed
    mx.clear_cache()
    for i in range(LAYERS):
        cache = init_cache(i, n, n, store, hashes)
        block = decoder(a.model, i)
        for k in lengths:
            if k != n:
                check_prefix(cache, k, targets[k]["layers"][i])
            check_branches(block, cache, k, branches[k])
        del cache, block
        mx.clear_cache()
        print("verified layer", i + 1, round(perf_counter() - start, 2), flush=True)
    if store.bytes_read != info["kv_bytes"] or store.packed_read != store.packed_bytes:
        raise ValueError("Expected exactly one data pass after archive validation")
    output = head(a.model)
    rows = []
    for k in lengths:
        actual = [
            {
                "prefix": k,
                "question": j,
                "input_tokens": seq[0].shape[1],
                "scores": [measure(output, output.norm(x)) for x in seq],
            }
            for j, seq in enumerate(branches[k])
        ]
        count = verify_choices(actual, targets[k]["candidate"])
        rows.append(
            {
                "tokens": k,
                "build_sha256": targets[k]["build"],
                "probe_sha256": targets[k]["probe"],
                "predictions": count,
                "branches": actual,
            }
        )
    return {
        "method": "verified_prefix_decoder",
        "identity": info,
        "context": cfg,
        "control_sha256": control_digest,
        "native_sha256": ref["reference_sha256"] if base else None,
        "extrapolated": a.extrapolate,
        "prefixes": rows,
        "layers_verified": LAYERS,
        "packed_read": store.packed_read,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "elapsed_s": perf_counter() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "control", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        metavar=("BUILD", "PROBE"),
        required=True,
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--ids", type=Path)
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--native", type=Path, help="Stock parent of a staged reference")
    p.add_argument("--control-sha256", help="Expected SHA-256 of the staged reference")
    p.add_argument(
        "--preflight",
        action="store_true",
        help="Check inputs only. Runs no decoder and verifies no predictions.",
    )
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose a fresh output file")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if args.preflight:
        print("Input checks only", [r["tokens"] for r in report["pairs"]])
    else:
        print([r["predictions"] for r in report["prefixes"]])
