"""Check saved reports from the long 1M-anchored experiment without MLX or KV files."""

import argparse
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from statistics import median

from dense_run import (
    FULL,
    INPUT_HASH,
    LIMIT,
    NATIVE,
    READBACKS,
    STAGED_HASH,
    digest,
    peak,
    read,
    summarize,
)

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
BASE = 8 * NATIVE
STEP = 2 * NATIVE
ROOT = STAGED_HASH
SEGMENTED = "c89de06a45b1aa71a09f08f43333b10a574c947856eb07322116a7c27bf5404e"
CONTEXT = {
    "max_position_embeddings": NATIVE,
    "rope_theta": 1000000,
    "rope_scaling": None,
    "use_sliding_window": False,
}
WIDTHS = (13, 12, 9)
PRIVATE = sum(WIDTHS) + 9
ROW = 28 * 2 * 2 * 128 * 2

# Reproduce each tuple with dense_reference.prepare(tok, n) on the original Python
# stream: tape size, SHA-256 of little-endian uint32 IDs and of the QBC1 tape.
PREFIXES = {
    1310720: (
        1128932,
        "aa5af3c1ab24a0eeeec7a4ffcd525c5e950be1874994a507134de300e2ade2f2",
        "5119b19bc9208db943ddcf3475086c83141f69b0b9a9b625b2620e2b8aa7fdb3",
    ),
    1572864: (
        1295275,
        "57894abbe78ac379ed7d1a883f9288031e3b05b8908551e6a5b021625e1751d4",
        "aeac37b2eab5254fdc0e62bc4e5db607ab6abc75af929104c0b6c553d225c28c",
    ),
    1835008: (
        1454804,
        "348b06952dd421fe5713ec6a739e91cd7244b2508112581638fd7e5e7ae3af19",
        "03d631fa04777eb60aa1c9f5fc7213051de907dfdb9d2acd0cf49c69405f2a28",
    ),
    2097152: (
        1615663,
        "f756a98cae86472adb7b62f23e93a536ce7ed64df60da19d62340561cdcf8944",
        "411157bdd20bd3e9bc8b678948e566a66a6fd1abf0eb4f32705024ac0635deee",
    ),
    2359296: (
        1779016,
        "d648bb3e4ed2d016017f4d1faca78aca7ac7c0d141e553f8655f477405b45cb9",
        "fe687ded5ce3bf3bc8fb4c2b73e01c53de91e83bfda0d347229461545c8956e0",
    ),
    2621440: (
        1940977,
        "a7803b59db8956f4d86ffbe9d9e3cc9f5244327d07f41db878b0a4187db6929b",
        "9b5637f2313a1816a4cddb0aea65e652204f2d908601d236c3dac11febbb8816",
    ),
    2883584: (
        2113611,
        "75b248904a90968765251498ec8d5d1d976ece62feb8d76497a2858721507ecb",
        "28d2d258e6a8497f95674e0335cc3b39354eb091c4c5adf07a362d623a6c5789",
    ),
    3145728: (
        2270956,
        "bf2282ec71e6481dff2d41753cca60413d98de234d8bbbcfcea478231e60083c",
        "d62c6ab4a9c062715e44221f753cc1e4365b48d31ee21b143287dee8a18757c3",
    ),
    3407872: (
        2434358,
        "abc4ca1f1e9e2bf9996fa04da62befcb6fcec53095f2588e14834363c4a489a9",
        "4fcf9fc29257624a5947e882903786c1b7f17f3c21c615421fe2d7a760fe2ff9",
    ),
    3670016: (
        2611237,
        "da6b12d15ac4ab361799f14d954da37ba33eb2af111f39b7630218c546ed566e",
        "e0375f14d9039ff069eb65e7e0db4d8dba7519a50d878c7308f14a821b53b304",
    ),
    3932160: (
        2778917,
        "c03c8be6b359cd0acca8b70499f68df5cf3ebc1128e9879598d63026953bd403",
        "3b99e8fc34c31c947eabaf0d587ab85aa9a2e81e64f9d148406e61bf5f20cd0a",
    ),
    4194304: (
        2930444,
        "f12bb1b3cb35239be3407f9a113f82eb3fa065c0786b3f0bdfdf13aa999ab3d4",
        "8050a57015cc7d3a87424f8210fab5445bffec318f1f543287181d69097513be",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def snapshot(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def pairs(segment):
    return [layer["kv_sha256"] for layer in segment["layers"]]


def anchor(folder, root, native):
    original, key = snapshot(root)
    stock, native_hash = snapshot(native)
    published, pinned = snapshot(RUNS / "research/seg-1048576.json")
    local = folder / "seg-1048576.json"
    previous, build_hash = snapshot(local) if local.is_file() else (published, pinned)
    prefix_path = folder / "prefix-audit-1048576.json"
    control = read(RUNS / "research/prefix-audit-1048576.json")
    prefix = read(prefix_path) if prefix_path.exists() else control
    segments = previous["segments"]
    require(
        key == ROOT
        and pinned == SEGMENTED
        and previous["tokens_verified"] == BASE
        and previous["native_checked"] == NATIVE
        and previous["producer"]["sha256"] == published["producer"]["sha256"]
        and previous["producer"]["implementation"]
        == published["producer"]["implementation"]
        and previous["packed_bytes"] == published["packed_bytes"]
        and [s["end"] for s in segments] == list(range(NATIVE, BASE + 1, NATIVE))
        and [pairs(s) for s in segments] == [pairs(s) for s in published["segments"]]
        and prefix["method"] == "verified_prefix_decoder"
        and prefix["identity"] == original["identity"]
        and prefix["context"] == CONTEXT
        and prefix["control_sha256"] == ROOT
        and prefix["native_sha256"] == native_hash
        and prefix["layers_verified"] == 28
        and prefix["packed_read"] == previous["packed_bytes"]
        and prefix["prefixes"][0]["build_sha256"] == build_hash
        and [r["tokens"] for r in prefix["prefixes"]]
        == [BASE, BASE - STEP, BASE - 2 * STEP]
        and all(
            r["predictions"] == 12 and r["branches"] == c["branches"]
            for r, c in zip(prefix["prefixes"], control["prefixes"], strict=True)
        )
        and original["reference_sha256"] == previous["reference_sha256"] == native_hash
        and stock["method"] == "stock_mlx_lm"
        and stock["identity"]["tokens"] == NATIVE
        and pairs(segments[0]) == stock["layer_sha256"]
        and original["identity"] == previous["identity"]
        and pairs(segments[-1]) == pairs(original)
        and all(
            s["last"] == original["suffix_blocks"][str(s["end"])] for s in segments
        ),
        "Unexpected stock control or million-token anchor",
    )
    return previous, native_hash


def check_score(score, width):
    require(
        score["hidden_elements"] == width * 1536
        and score["logits_elements"] == 151936
        and type(score["token"]) is int
        and 0 <= score["token"] < 151936
        and valid_hash(score["hidden_sha256"])
        and valid_hash(score["logits_sha256"]),
        "Invalid hidden, vocabulary or greedy prediction record",
    )


def check_build(build, previous, n, native_hash):
    size, ids, tape = PREFIXES[n]
    expected = dict(
        previous["identity"],
        tokens=n,
        kv_bytes=n * ROW,
        tape_bytes=size,
        input_sha256=ids,
        tape_sha256=tape,
    )
    segments = build["segments"]
    require(
        build["identity"] == expected
        and build["reference_sha256"] == native_hash
        and build["native_checked"] == build["segment"] == NATIVE
        and build["extrapolated"] is True
        and build["target_tokens"] == FULL
        and build["checkpoint_layers"] == 1
        and build["producer"] == previous["producer"]
        and build["resumed_after"] in (n - STEP, n - NATIVE, n)
        and previous["packed_bytes"] < build["packed_bytes"] < n * ROW
        and build["manifest_bytes"] > previous["manifest_bytes"]
        and valid_hash(build["manifest_sha256"])
        and segments[:-2] == previous["segments"]
        and [s["end"] for s in segments[-2:]] == [n - NATIVE, n],
        f"Wrong prefix, producer or segment history at {n}",
    )
    require(
        build["manifest_sha256"] != previous["manifest_sha256"]
        and len({h for segment in segments for pair in pairs(segment) for h in pair})
        == 56 * len(segments),
        f"Repeated manifest or KV fingerprint at {n}",
    )
    for segment in segments[-2:]:
        check_score(segment["last"], 512)
        require(
            len(segment["layers"]) == 28
            and segment["stock_blocks"] == 0
            and all(
                len(layer["kv_sha256"]) == 2
                and all(map(valid_hash, layer["kv_sha256"]))
                and layer["producer_sha256"] == build["producer"]["sha256"]
                and valid_hash(layer["hidden_sha256"])
                and positive(layer["seconds"])
                for layer in segment["layers"]
            ),
            f"Incomplete layer records at {segment['end']}",
        )


def check_reader(build, probe, n):
    suffix = probe["suffix"]
    last = build["segments"][-1]["last"]
    packed = build["packed_bytes"]
    require(
        probe["method"] == "split"
        and probe["identity"] == build["identity"]
        and probe["uncached_workers"] == 4
        and probe["parallel"] is True
        and probe["after_all_tokens"] is True
        and probe["extrapolated"] is True
        and not any(
            probe.get(k)
            for k in ("resident", "prefetch", "prefetch_keys_only", "mapped_workers")
        )
        and positive(probe["open_s"])
        and suffix["prefix"] == n - 512
        and suffix["scores"] == [last]
        and positive(suffix["seconds"])
        and suffix["first_s"] == suffix["seconds"]
        and suffix["read_bytes"] == (n - 512) * ROW
        and suffix["packed_bytes_read"] == packed,
        f"Wrong reader mode or reopen control at {n}",
    )
    for j, (row, width) in enumerate(zip(probe["branches"], WIDTHS, strict=True)):
        require(
            row["question"] == j
            and row["input_tokens"] == width
            and row["prefix"] == n
            and len(row["scores"]) == 4
            and row["read_bytes"] == 4 * n * ROW
            and row["packed_bytes_read"] == 4 * packed
            and positive(row["seconds"])
            and positive(row["first_s"])
            and row["first_s"] < row["seconds"],
            f"Wrong prompt, reads or duration at {n}",
        )
        for i, score in enumerate(row["scores"]):
            check_score(score, 1 if i else width)


def source_hash(name):
    return digest(HERE / (name + ".py"))


def reference_sources():
    return {
        k: source_hash(k)
        for k in ("streamed_reference", "full_reference", "reference_checkpoint")
    }


def input_proof(folder):
    """The complete tape is available before all dense layers are built."""
    name = f"inputs-{FULL}"
    doc, proof = snapshot(folder / (name + ".json"))
    require(
        proof == INPUT_HASH
        and doc["script_sha256"] == source_hash("attention_inputs")
        and doc["matched_ids"] == FULL
        and doc["pages_checked"] == 64
        and [r["tokens"] for r in doc["prefixes"]] == [NATIVE, BASE, *PREFIXES]
        and all(
            (r["tape_bytes"], r["input_sha256"], r["tape_sha256"])
            == PREFIXES[r["tokens"]]
            for r in doc["prefixes"][2:]
        ),
        "Invalid or different 4M input archive",
    )
    return attempts(folder, name, proof, "attention_inputs")[0]


def check_readback(doc, build, build_hash):
    """Require decoded file evidence in addition to the producer's tensor hashes."""
    n = build["tokens_verified"]
    hashes = {
        "build": build_hash,
        "native": build["reference_sha256"],
        "staged": ROOT,
        "base": ROOT,
        "first": digest(RUNS / "overnight/aligned-full.json"),
        "extension": digest(RUNS / "overnight/million-extension.json"),
        "script": source_hash("history_readback"),
        "manifest": build["manifest_sha256"],
        "tape": PREFIXES[FULL][2],
    }
    for name in ("packed_kv.py", "bf16_codec.c", "cone.py", "prefix_audit.py"):
        hashes[name] = digest(HERE / name)
    sizes = [NATIVE, 4 * NATIVE, BASE, 2 * BASE, FULL]
    require(
        n in READBACKS
        and doc["sha256"] == hashes
        and doc["verified_through"] == n
        and doc["archive_ids"] == FULL
        and doc["packed_bytes"] == build["packed_bytes"]
        and doc["decoded_bytes"] == n * ROW
        and doc["layers"] == 28
        and doc["cumulative_digests"] == 56 * (n // NATIVE)
        and doc["stock_tokens"] == NATIVE
        and doc["first_layer_prefixes"] == [k for k in sizes if k <= n]
        and doc["matched_block_ends"] == list(range(NATIVE, BASE + 1, NATIVE))
        and doc["staged_full_prefix"] == BASE
        and doc["append_only_range"] == [BASE, BASE + NATIVE]
        and doc["append_only_bytes"] == NATIVE * ROW
        and positive(doc["seconds"]),
        f"Unverified packed files at {n}",
    )


def check_reference(build, audit, hidden, n, anchor_hash, hashes, native_hash):
    start = n - STEP
    end = build["segments"][-1]
    require(
        audit["method"] == "stock_layer_audit"
        and audit["context"] == CONTEXT
        and audit["implementation"] == reference_sources()
        and audit["anchor_sha256"] == anchor_hash
        and audit["extrapolated"] is True
        and audit["build_sha256"] == hashes["build"]
        and audit["probe_sha256"] == hashes["probe"]
        and audit["layer_sha256"] == pairs(end)
        and audit["last"] == end["last"]
        and audit["predictions"] == 12
        and [(b["question"], b["input_tokens"], b["prefix"]) for b in audit["branches"]]
        == [(j, width, n) for j, width in enumerate(WIDTHS)]
        and valid_hash(audit["hidden_file_sha256"])
        and audit["bytes_per_checkpoint"] == (STEP + PRIVATE) * 3072
        and len(audit["layer_seconds"]) == 28
        and all(map(positive, audit["layer_seconds"])),
        f"Invalid full-width reference at {n}",
    )
    require(
        hidden["sha256"]
        == {
            "build": hashes["build"],
            "reference": hashes["audit"],
            "native": native_hash,
            "checkpoint": audit["hidden_file_sha256"],
            "script": source_hash("hidden_audit"),
        }
        and hidden["raw_final_ranges"] == [[start, n - NATIVE], [n - NATIVE, n]]
        and hidden["normalized_block_ends"] == [n - NATIVE, n]
        and hidden["normalized_values"] == 2 * 512 * 1536
        and hidden["logits"] == 2 * 151936
        and hidden["branch_rows_excluded"] == PRIVATE,
        f"Unverified hidden rows at {n}",
    )


def attempts(folder, name, report_hash, script):
    """The wrapper rotates interrupted runs to NAME.UNIXTIME.time."""
    result = {}
    final = name + ".time"
    receipt = folder / (name + ".receipt")
    if receipt.exists():
        proof = read(receipt)
        final = proof["time"]
        require(
            re.fullmatch(re.escape(name) + r"\.[0-9a-f]{32}\.time", final)
            and proof["source"] == source_hash(script)
            and proof["result"] == report_hash,
            f"Invalid receipt for {name}",
        )
    paths = set(folder.glob(name + ".*.time"))
    if (folder / (name + ".time")).exists():
        paths.add(folder / (name + ".time"))
    for path in sorted(paths | {folder / final}):
        if not path.exists():
            result[path.name] = None
            continue
        text = path.read_text()
        times = re.findall(r"^\s*([0-9.]+)\s+real\b", text, re.MULTILINE)
        try:
            seconds = float(times[0]) if len(times) == 1 else None
            value = peak(path)
        except ValueError:
            seconds = value = None
        result[path.name] = (
            {"peak_bytes": value, "real_s": seconds, "sha256": digest(path)}
            if positive(seconds)
            else None
        )
    if receipt.exists() and result[final]:
        require(
            proof["timing"] == result[final]["sha256"], f"Timing changed for {name}"
        )
    return result, result[final]


def metrics(records):
    known = [r for r in records.values() if r]
    return {
        "attempts": len(records),
        "incomplete": [name for name, record in records.items() if not record],
        "observed_peak_bytes": max((r["peak_bytes"] for r in known), default=None),
        # Keep published timing totals identical across Python 3.11 and 3.12.
        "recorded_real_s": math.fsum(r["real_s"] for r in known),
    }


def build_measurements(build, records, final):
    """Compare two clock sources and keep peak samples even across interruptions."""
    layers = [r for s in build["segments"][-2:] for r in s["layers"]]
    internal = build["last_process_s"]
    require(positive(internal), "Missing builder duration")
    reported = metrics(records)
    external = reported["observed_peak_bytes"]
    checkpoints = [r.get("process_peak_through_checkpoint") for r in layers]
    require(
        all(v is None or (type(v) is int and v > 0) for v in checkpoints),
        "Invalid builder checkpoint peak",
    )
    sampled = max((v for v in checkpoints if v), default=None)
    conflicts = []
    if final and final["real_s"] + 0.01 < internal:
        conflicts.append("External duration shorter than internal builder timer")
    if sampled and external and sampled > external:
        conflicts.append("Checkpoint footprint exceeds all recorded external peaks")
    return {
        "layer_seconds": sum(r["seconds"] for r in layers),
        "last_process_s": internal,
        "external_last_s": final["real_s"] if final else None,
        "external_peak_bytes": external,
        "checkpoint_peak_bytes": sampled,
        "observed_peak_bytes": max(external or 0, sampled or 0) or None,
        "conflicts": conflicts,
    }


def verify(
    folder,
    through,
    root=RUNS / "overnight/million-build.json",
    native=RUNS / "overnight/native-reference.json",
):
    require(
        through in PREFIXES,
        "Expected a 262144-position increment after 1048576 up to 4194304",
    )
    previous, native_hash = anchor(folder, root, native)
    parent_hash = ROOT
    links, results = [], []
    times = {category: {} for category in ("build", "query", "validation")}
    times["input_verification"] = input_proof(folder)
    for n in range(BASE + STEP, through + 1, STEP):
        names = {
            "build": f"seg-{n}",
            "probe": f"probe-{n}-after",
            "audit": f"audit-{n}",
            "hidden": f"hidden-{n}",
            "chain": f"chain-{n}",
        }
        docs, hashes = {}, {}
        scripts = {
            "build": "segmented_dense",
            "probe": "packed_probe",
            "audit": "streamed_reference",
            "hidden": "hidden_audit",
            "chain": "reference_chain",
        }
        if n in READBACKS:
            names["readback"] = f"readback-{n}"
            scripts["readback"] = "history_readback"
        for kind, name in names.items():
            docs[kind], hashes[kind] = snapshot(folder / (name + ".json"))
            category = {"build": "build", "probe": "query"}.get(kind, "validation")
            records, final = attempts(folder, name, hashes[kind], scripts[kind])
            times[category].update(records)
            if kind == "probe":
                current = final
            if kind == "build":
                build_stats = build_measurements(docs[kind], records, final)
            if kind == "readback" and final:
                require(
                    final["real_s"] + 0.01 >= docs[kind]["seconds"],
                    f"Disk check time excludes recorded work at {n}",
                )
        build, probe, audit, hidden = (
            docs[k] for k in ("build", "probe", "audit", "hidden")
        )
        check_build(build, previous, n, native_hash)
        require(probe["build_sha256"] == hashes["build"], f"Unbound reader at {n}")
        summary = summarize(build, probe, audit, hidden, n - STEP, n)
        # A partial export has a prefix identity. The actual cache directory
        # always retains the entire 4M tape, even at an earlier milestone.
        summary["prefix_tape_bytes"] = summary.pop("history_bytes")
        check_reader(build, probe, n)
        check_reference(build, audit, hidden, n, parent_hash, hashes, native_hash)
        if n in READBACKS:
            check_readback(docs["readback"], build, hashes["build"])
            summary["readback_digests"] = docs["readback"]["cumulative_digests"]
        links.append(
            {
                "from": n - STEP,
                "to": n,
                "layers": 28,
                "predictions": 12,
                **{k: hashes[k] for k in ("build", "probe", "audit")},
            }
        )
        require(
            docs["chain"]
            == {
                "script": source_hash("reference_chain"),
                "root": ROOT,
                "root_tokens": BASE,
                "context": CONTEXT,
                "links": links,
            },
            f"Broken ancestry at {n}",
        )
        branches = probe["branches"]
        elapsed = sum(b["seconds"] for b in branches)
        if current:
            require(
                current["real_s"] + 0.01
                >= elapsed + probe["open_s"] + probe["suffix"]["seconds"],
                f"Reader time excludes recorded work at {n}",
            )
        summary.update(
            sha256=hashes,
            build_measurements=build_stats,
            matched_kv_digests=sum(len(pair) for pair in audit["layer_sha256"]),
            matched_raw_hidden_rows=hidden["raw_final_rows"],
            matched_normalized_boundary_values=hidden["normalized_values"],
            matched_boundary_logits=hidden["logits"],
            input_sha256=build["identity"]["input_sha256"],
            tape_sha256=build["identity"]["tape_sha256"],
            manifest_sha256=build["manifest_sha256"],
            query_process_peak_bytes=current["peak_bytes"] if current else None,
            logical_bytes_per_prediction=n * ROW,
            packed_bytes_per_prediction=build["packed_bytes"],
            manifest_bytes=build["manifest_bytes"],
            raw_kv_bytes=n * ROW,
            open_s=probe["open_s"],
            reopen_control_s=probe["suffix"]["seconds"],
            branch_total_s=elapsed,
            median_branch_s=median(b["seconds"] for b in branches),
            packed_branch_reads_bytes=12 * build["packed_bytes"],
            logical_branch_reads_bytes=12 * n * ROW,
            reader_process_real_s=current["real_s"] if current else None,
            query_attempts=metrics(
                {
                    k: v
                    for k, v in times["query"].items()
                    if k.startswith(names["probe"] + ".")
                }
            ),
        )
        results.append(summary)
        previous, parent_hash = build, hashes["audit"]

    totals = {k: metrics(v) for k, v in times.items()}
    totals["build"]["external_peak_bytes"] = totals["build"]["observed_peak_bytes"]
    totals["build"]["observed_peak_bytes"] = (
        max(
            (r["build_measurements"]["observed_peak_bytes"] or 0 for r in results),
            default=0,
        )
        or None
    )
    conflicts = [r["tokens"] for r in results if r["build_measurements"]["conflicts"]]
    if conflicts:
        # Never present the sum of inconsistent times as a measured build duration.
        totals["build"]["recorded_real_s"] = None
    query = totals["query"]
    passed = not query["incomplete"] and query["observed_peak_bytes"] < LIMIT
    return {
        "through": through,
        "root_sha256": ROOT,
        "native_sha256": native_hash,
        "input_proof_sha256": INPUT_HASH,
        "archive_ids_verified": FULL,
        "archive_bytes_on_disk": PREFIXES[FULL][0],
        "anchor_tokens": BASE,
        "independent_rows_after_anchor": through - BASE,
        "reader_limit_bytes_exclusive": LIMIT,
        "reader_passed": passed,
        "full_4m_reader_passed": through == FULL and passed,
        "timing_files_complete": all(not v["incomplete"] for v in totals.values()),
        "build_measurements_consistent": not conflicts,
        "build_measurement_conflicts": conflicts,
        "processes": totals,
        "timings": times,
        "boundaries": results,
        "scope": [
            "Saved report consistency only. The original runs performed model inference and decoded the KV.",
            "Stock through 131072. The staged 1048576 anchor lacks complete raw hidden comparisons. Later positions extrapolate.",
            "Input verification is separate. The other totals cover available extension attempts only. Legacy build peaks are incomplete. Only the query process is budgeted.",
            "Branch times and logical reads exclude archive opening and the 512-row reopen control. Each question scans all historical KV per prediction without replaying history.",
            "Logical decoded and packed reads are not physical disk traffic. No practical latency claim.",
            "Deleted retry logs cannot be detected from the remaining reports.",
        ],
    }


def inspect_checkpoint(folder, n, root, native, checkpoint):
    """Inspect only the last committed full-width layer, ignoring pending writes."""
    require(n in PREFIXES, "Unknown extension boundary")
    previous, native_hash = anchor(folder, root, native)
    parent = ROOT
    if n > BASE + STEP:
        earlier = verify(folder, n - STEP, root, native)
        previous = read(folder / f"seg-{n - STEP}.json")
        parent = earlier["boundaries"][-1]["sha256"]["audit"]
    build, build_key = snapshot(folder / f"seg-{n}.json")
    probe, probe_key = snapshot(folder / f"probe-{n}-after.json")
    check_build(build, previous, n, native_hash)
    check_reader(build, probe, n)
    require(probe["build_sha256"] == build_key, "Reader belongs to another build")
    path = checkpoint / "audit.json"
    state, key = snapshot(path)
    depth = len(state["hashes"])
    require(
        1 <= depth <= 28
        and state["inputs"]
        == {
            "identity": build["identity"],
            "build": build_key,
            "probe": probe_key,
            "anchor": parent,
            "direct": True,
            "implementation": reference_sources(),
        }
        and state["hashes"] == pairs(build["segments"][-1])[:depth]
        and len(state["times"]) == depth
        and all(map(positive, state["times"])),
        "Mismatched reference checkpoint",
    )
    saved = checkpoint / f"hidden-{depth}.bf16"
    size = (STEP + PRIVATE) * 3072
    require(
        not saved.is_symlink()
        and saved.stat().st_size == size
        and digest(saved) == state["sha256"],
        "Invalid saved hidden rows",
    )
    require(digest(path) == key, "Checkpoint advanced during inspection. Retry.")
    return {
        "method": "reference_checkpoint_inspection",
        "target": n,
        "anchor_tokens": n - STEP,
        "completed_layers": depth,
        "layer_seconds": sum(state["times"]),
        "checkpoint_bytes": size,
        "checkpoint_sha256": state["sha256"],
        "journal_sha256": key,
        "inputs": state["inputs"],
        "scope": "Saved layer only. Boundary predictions and final hidden rows require a completed comparison.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument(
        "--root", type=Path, default=RUNS / "overnight/million-build.json"
    )
    parser.add_argument(
        "--native", type=Path, default=RUNS / "overnight/native-reference.json"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Inspect a reference in progress without running inference or accepting a boundary",
    )
    args = parser.parse_args()
    try:
        params = args.directory, args.through, args.root, args.native
        result = (
            inspect_checkpoint(*params, args.checkpoint)
            if args.checkpoint
            else verify(*params)
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as stream:
            print(output, file=stream)
    else:
        print(output)
    if not args.checkpoint and (
        not result["reader_passed"] or not result["timing_files_complete"]
    ):
        raise SystemExit(1)
