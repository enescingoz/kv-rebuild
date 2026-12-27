"""Recompute each suffix with native caches and compare every boundary.

The only reused state is a previously checked prefix. The first anchor comes
from the direct token-major LanguageModel run. This verifier never consumes
the candidate's final hidden rows or its grouped top-k routine as inputs.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from footprint import peak_bytes

from .audit import compare_states, prefix_evidence, require
from .build import get_recurrent, log, recurrent
from .corpus import encoder, history
from .history import (
    CHUNK,
    LAYERS,
    path_for,
    read_report,
    read_tokens,
    report_path,
    save_json,
    sha,
)
from .prefill import tile_selector
from .reference import dense_cache, sha_prefix
from .weights import MODEL, REVISION, Store, digest, state_digests


def steps(root, anchor, end):
    work = []
    while end > anchor:
        manifest = read_report(root, end)
        require(
            manifest["revision"] == REVISION and manifest["model"] == MODEL,
            "Revision mismatch",
        )
        before = manifest["start"]
        require(
            before >= anchor
            and manifest["previous"] == sha(report_path(root, before).read_bytes()),
            "Invalid predecessor",
        )
        work.append(manifest)
        end = before
    require(end == anchor, "Target is not a descendant of the requested anchor")
    return list(reversed(work))


def metadata(root, anchor):
    chain = steps_from_zero(root, anchor)
    manifest = chain[-1]
    return prefix_evidence(
        manifest,
        {
            "prefix": anchor,
            "prefix_sha256": manifest["tokens"]["sha256"],
            "checkpoint_sha256": sha(report_path(root, anchor).read_bytes()),
            "hidden": {k: v for c in chain for k, v in c["hidden"].items()},
        },
    )


def steps_from_zero(root, n):
    parts = []
    while n:
        record = read_report(root, n)
        parts.append(record)
        n = record["start"]
        require(
            record["previous"]
            == (sha(report_path(root, n).read_bytes()) if n else None),
            "Broken anchor",
        )
    return list(reversed(parts))


def compare_rows(a, b, at):
    require(len(a) == len(b), f"Wrong state count at {at}")
    for j, (x, y) in enumerate(zip(a, b, strict=True)):
        require(x == y, f"State mismatch at {at}, tensor {j}: {x} vs {y}")


def reference_segment(st, root, ids, manifest, tile):
    start, end = manifest["start"], manifest["end"]
    require(
        np.array_equal(ids[:end], read_tokens(root, manifest["tokens"])),
        "Changed token history",
    )
    tic = time.perf_counter()
    prior = read_report(root, start)
    inputs = [
        mx.array(ids[p : min(p + CHUNK, end)], dtype=mx.int32)[None]
        for p in range(start, end, CHUNK)
    ]
    embed = st.embed()
    activations = [mx.tile(embed(x), (1, 1, 4)) for x in inputs]
    mx.eval(activations)
    del embed
    snapshot = get_recurrent(root, start)
    checked = []
    for i in range(40):
        b = st.layer(i)
        if i in LAYERS:
            cache = dense_cache(root, i, start, end - start)
            # Do not trust the candidate's derived index. Clear and rebuild it
            # on the first reference chunk using every raw historical key.
            current = state_digests(cache)[:4] + [
                sha_prefix(path_for(root, i, "pool"), start * 64),
                4,
            ]
            if tile < CHUNK:
                tile_selector(b.self_attn.indexer, tile)
        else:
            cache = recurrent(i, snapshot)
            current = state_digests(cache)
        compare_rows(current, prior["layers"][i]["state"], f"prefix {start} layer {i}")
        position = start
        for j, x in enumerate(inputs):
            size = x.shape[1]
            pos = mx.arange(position, position + size, dtype=mx.int32)[None]
            h = b(activations[j], x, None if b.is_linear else "causal", cache, pos)
            mx.eval(h, cache.state)
            if i in LAYERS and j == 0:
                require(
                    digest(cache.index_block_keys[:, :, : start // 4]) == current[4],
                    f"Index changed at layer {i}",
                )
            activations[j] = h
            position += size
        observed = state_digests(cache)
        compare_rows(
            observed, manifest["layers"][i]["state"], f"candidate {end} layer {i}"
        )
        checked.append(observed)
        if i in LAYERS:
            if tile < CHUNK:
                del b.self_attn.indexer.select_from_projected
            log(
                "recomputed",
                start,
                "to",
                end,
                "layer",
                i + 1,
                round(time.perf_counter() - tic, 2),
            )
        del b, cache
    hidden = {
        str(start + j * CHUNK + t.shape[1]): digest(t)
        for j, t in enumerate(activations)
    }
    require(hidden == manifest["hidden"], "Final hidden rows differ")
    return {
        "start": start,
        "end": end,
        "tile": tile,
        "checkpoint_sha256": sha(report_path(root, end).read_bytes()),
        "state": checked,
        "hidden": hidden,
        "prefix_sha256": manifest["tokens"]["sha256"],
        "peak_process_bytes": peak_bytes(),
        "elapsed": time.perf_counter() - tic,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument(
        "--direct", required=True, type=Path, help="Independent token-major anchor"
    )
    p.add_argument("--output", required=True, type=Path, help="Resumable certificate")
    p.add_argument("--through", required=True, type=int)
    p.add_argument("--tile", type=int, default=CHUNK)
    args = p.parse_args()
    if args.tile < 4 or args.tile > CHUNK or args.tile % 4:
        p.error("The tile must be an aligned number of rows from 4 to 2048")
    direct = json.loads(args.direct.read_bytes())
    root = args.root
    anchor = direct["prefix"]
    require(0 < anchor < args.through, "Expected an earlier direct anchor")
    mx.set_cache_limit(16 << 20)
    expected = metadata(root, anchor)
    compare_states(expected, direct)
    require(
        direct["revision"] == REVISION and direct["model"] == MODEL,
        "Unexpected direct model",
    )
    records = steps(root, anchor, args.through)
    report = {
        "model": MODEL,
        "revision": REVISION,
        "direct_sha256": sha(args.direct.read_bytes()),
        "anchor": anchor,
        "initial_checkpoint": expected["checkpoint_sha256"],
        "extensions": [],
    }
    if args.output.exists():
        old = json.loads(args.output.read_bytes())
        require(
            all(old[k] == v for k, v in report.items() if k != "extensions"),
            "Wrong certificate anchor",
        )
        require(len(old["extensions"]) <= len(records), "Cannot shorten a certificate")
        for observed, record in zip(old["extensions"], records, strict=False):
            n = record["end"]
            require(
                observed["end"] == n
                and observed["start"] == record["start"]
                and observed["checkpoint_sha256"]
                == sha(report_path(root, n).read_bytes()),
                "Stale certificate",
            )
            require(
                observed["hidden"] == record["hidden"]
                and observed["state"] == [x["state"] for x in record["layers"]],
                "Changed certificate values",
            )
        report = old
    ids, _ = history(encoder(args.model), args.through)
    require(sha(ids[:anchor]) == direct["prefix_sha256"], "Changed anchor tokens")
    st = Store(args.model, root)
    try:
        for record in records[len(report["extensions"]) :]:
            result = reference_segment(st, root, ids, record, args.tile)
            report["extensions"].append(result)
            save_json(args.output, report)
            log("reference checkpoint", record["end"], "matched")
            mx.clear_cache()
    finally:
        st.close()


if __name__ == "__main__":
    main()
