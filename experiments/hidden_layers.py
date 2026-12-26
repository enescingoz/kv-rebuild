"""Check a committed reference layer against both raw hidden segments."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import attention_evidence as proof
from dense_run import NATIVE, STAGED, read

ROW_BYTES = 1536 * 2


def measure(stream, expected, *, rows=NATIVE, extra=proof.PRIVATE):
    """Check BF16 archive rows independently of the trailing prompt rows."""
    whole = sha256()
    segments = []
    for target in expected:
        part = sha256()
        for start in range(0, rows, 512):
            size = min(rows - start, 512) * ROW_BYTES
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated intermediate rows")
            part.update(data)
            whole.update(data)
        if part.hexdigest() != target:
            raise ValueError("Intermediate hidden rows differ from builder")
        segments.append(part.hexdigest())
    tail = stream.read(extra * ROW_BYTES)
    if len(tail) != extra * ROW_BYTES or stream.read(1):
        raise ValueError("Wrong private prompt length")
    whole.update(tail)
    return whole.hexdigest(), segments


def capture(directory, n, checkpoint):
    native = STAGED.with_name("native-reference.json")
    saved = proof.inspect_checkpoint(directory, n, STAGED, native, checkpoint)
    depth = saved["completed_layers"]
    build, key = proof.snapshot(directory / f"seg-{n}.json")
    proof.require(key == saved["inputs"]["build"], "Builder changed")
    expected = [
        segment["layers"][depth - 1]["hidden_sha256"]
        for segment in build["segments"][-2:]
    ]
    with (checkpoint / f"hidden-{depth}.bf16").open("rb") as stream:
        whole, parts = measure(stream, expected)
    proof.require(whole == saved["checkpoint_sha256"], "Checkpoint changed")
    return {
        "layer": depth,
        "journal_sha256": saved["journal_sha256"],
        "checkpoint_sha256": whole,
        "segments_sha256": parts,
    }


def collect(directory, n, checkpoint, samples):
    """Read one finite reference pass without touching its journal or pending file."""
    samples.mkdir(parents=True, exist_ok=True)
    for depth in range(1, 28):
        out = samples / f"layer-{depth}.json"
        if out.exists():
            if read(out)["layer"] != depth:
                raise ValueError("Wrong layer in saved sample")
            continue
        journal = checkpoint / "audit.json"
        while not journal.is_file() or len(read(journal)["hashes"]) < depth:
            time.sleep(5)
        if len(read(journal)["hashes"]) != depth:
            raise ValueError(f"Missed layer {depth}. Its rows are no longer available.")
        sample = capture(directory, n, checkpoint)
        proof.require(sample["layer"] == depth, f"Missed layer {depth}")
        with out.open("x") as stream:
            print(json.dumps(sample, indent=2), file=stream)
        print(f"Matched {proof.STEP:,} rows at layer {depth}", flush=True)


def compare(build, audit, samples):
    """Reconstruct each committed journal from the completed reference."""
    inputs = {
        "identity": audit["identity"],
        "build": audit["build_sha256"],
        "probe": audit["probe_sha256"],
        "anchor": audit["anchor_sha256"],
        "direct": audit["direct_buffer"],
        "implementation": audit["implementation"],
    }
    proof.require(len(samples) == 27, "Need layers 1 through 27")
    for depth, sample in enumerate(samples, 1):
        expected = [
            seg["layers"][depth - 1]["hidden_sha256"] for seg in build["segments"][-2:]
        ]
        journal = {
            "inputs": inputs,
            "hashes": audit["layer_sha256"][:depth],
            "times": audit["layer_seconds"][:depth],
            "sha256": sample["checkpoint_sha256"],
        }
        raw = json.dumps(journal, indent=2, allow_nan=False).encode()
        proof.require(
            proof.valid_hash(journal["sha256"])
            and sample["layer"] == depth
            and sample["journal_sha256"] == sha256(raw).hexdigest()
            and sample["segments_sha256"] == expected,
            f"Wrong journal or segment at layer {depth}",
        )


def report(directory, n, samples):
    boundary = proof.verify(directory, n)["boundaries"][-1]
    build, key = proof.snapshot(directory / f"seg-{n}.json")
    audit, ref = proof.snapshot(directory / f"audit-{n}.json")
    hashes = boundary["sha256"]
    proof.require(key == hashes["build"] and ref == hashes["audit"], "Reports changed")
    compare(build, audit, samples)
    return {
        "method": "intermediate_hidden_rows",
        "through": n,
        "anchor_tokens": n - proof.STEP,
        "build_sha256": key,
        "reference_sha256": ref,
        "final_hidden_audit_sha256": hashes["hidden"],
        "rows_per_layer": proof.STEP,
        "bf16_values_per_row": ROW_BYTES // 2,
        "prompt_rows_excluded_per_layer": proof.PRIVATE,
        "intermediate_layers": samples,
        "intermediate_rows": len(samples) * proof.STEP,
        "final_rows": boundary["matched_raw_hidden_rows"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--through", type=int, required=True, choices=proof.PREFIXES)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Read one active reference as it commits layers 1 to 27",
    )
    a = p.parse_args()
    if a.checkpoint:
        collect(a.directory, a.through, a.checkpoint, a.samples)
    else:
        records = [read(a.samples / f"layer-{d}.json") for d in range(1, 28)]
        print(json.dumps(report(a.directory, a.through, records), indent=2))
