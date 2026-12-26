"""Build, query and independently check a packed Qwen prefix on macOS."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
from uuid import uuid4

HERE = Path(__file__).resolve().parent
LIMIT = 5_000_000_000
FULL = 4194304
NATIVE = 131072
MILLION = 8 * NATIVE
# Check both forms of handoff, first from the staged anchor and then from
# a verified extension. Repeat the file checks at each whole-million stop.
READBACKS = (MILLION + 2 * NATIVE, MILLION + 4 * NATIVE, 2 * MILLION, 3 * MILLION, FULL)
STAGED = HERE.parent / "runs/overnight/million-build.json"
STAGED_HASH = "e2b9477574da862f825549bbaa9d0edadbeef2e8aa7e0a99d0981786124b6b84"
INPUT_HASH = "f8c0e3c30ca59f01842b5d29d7a7d90386a273dbfb0fc036955416a7d276220a"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def peak(path):
    values = [
        int(line.split()[0])
        for line in path.read_text().splitlines()
        if line.strip().endswith("peak memory footprint")
    ]
    if len(values) != 1 or values[0] <= 0:
        raise ValueError(f"Missing or ambiguous peak in {path.name}")
    return values[0]


def summarize(build, probe, audit, hidden, parent, n):
    """All claims here apply to this boundary alone, after chain verification."""
    branches = probe["branches"]
    scores = [s for row in branches for s in row["scores"]]
    if (
        audit["passed"] is not True
        or audit["row_storage"] != "disk"
        or audit["direct_buffer"] is not True
        or audit["anchor_tokens"] != parent
        or audit["independently_computed_rows"] != n - parent
        or audit["identity"] != build["identity"]
        or probe["identity"] != build["identity"]
        or build["tokens_verified"] != n
        or build["identity"]["tokens"] != n
        or hidden["raw_final_rows"] != n - parent
        or hidden["tokens"] != n
        or hidden["anchor"] != parent
        or hidden["sha256"]["checkpoint"] != audit["hidden_file_sha256"]
        or len(audit["layer_sha256"]) != 28
        or probe.get("uncached_workers") != 4
        or not probe["after_all_tokens"]
        or len(branches) != 3
        or len(scores) != 12
        or len(audit["branches"]) != len(branches)
        or any(
            b["prefix"] != n
            or len(b["scores"]) != 4
            or b["scores"] != a["scores"]
            or b["packed_bytes_read"] != 4 * build["packed_bytes"]
            or not 0 < b["first_s"] < b["seconds"]
            for a, b in zip(audit["branches"], branches, strict=True)
        )
    ):
        raise ValueError("Incomplete comparison or unexpected reader")
    return {
        "tokens": n,
        "independent_new_rows": n - parent,
        "packed_bytes": build["packed_bytes"],
        "history_bytes": build["identity"]["tape_bytes"],
        "matched_predictions": len(scores),
        "matched_logits": sum(s["logits_elements"] for s in scores),
        "matched_hidden": sum(s["hidden_elements"] for s in scores),
        "median_first_s": median(b["first_s"] for b in branches),
        "median_following_tok_s": median(
            3 / (b["seconds"] - b["first_s"]) for b in branches
        ),
    }


def run_step(root, name, script, args):
    """Keep every timing, publish only a complete JSON result and pin it for resume."""
    out = root / f"{name}.json"
    receipt = root / f"{name}.receipt"
    record = receipt.with_suffix(".new")
    source = HERE / (script + ".py")
    key = {"source": digest(source), "args": list(map(str, args))}
    if receipt.exists() or record.exists():
        # A process may exit between publishing the result and its receipt.
        # Recover the incomplete pair only if all contents are still bound.
        complete = receipt.exists()
        recorded = read(receipt if complete else record)
        if not re.fullmatch(
            re.escape(name) + r"\.[0-9a-f]{32}\.time", recorded["time"]
        ):
            raise ValueError(f"Wrong timing for {name}")
        timing = root / recorded["time"]
        tmp = root / ("." + timing.with_suffix(".json").name)
        payload = out if complete or out.exists() else tmp
        if (
            payload.is_symlink()
            or timing.is_symlink()
            or recorded
            != dict(
                key, result=digest(payload), time=timing.name, timing=digest(timing)
            )
        ):
            raise ValueError(f"{name} changed after completion")
        if not complete:
            peak(timing)
            if payload == tmp:
                tmp.replace(out)
            record.replace(receipt)
    else:
        if out.exists():
            raise ValueError(f"Unidentified output {out}")
        tag = uuid4().hex
        timing = root / f"{name}.{tag}.time"
        tmp = root / f".{name}.{tag}.json"
        subprocess.run(
            [
                "/usr/bin/time",
                "-lo",
                timing,
                sys.executable,
                "-B",
                source,
                *args,
                "--out",
                tmp,
            ],
            check=True,
        )
        peak(timing)
        result = read(tmp)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON report")
        writing = root / f".{name}.{tag}.receipt"
        with writing.open("x") as stream:
            json.dump(
                dict(key, result=digest(tmp), time=timing.name, timing=digest(timing)),
                stream,
            )
            stream.flush()
            os.fsync(stream.fileno())
        writing.replace(record)
        tmp.replace(out)
        record.replace(receipt)
    paths = sorted(root.glob(f"{name}.*.time"))
    if not paths:
        raise ValueError(f"Missing timing for {name}")
    peaks = {}
    for path in paths:
        try:
            peaks[path.name] = peak(path)
        except ValueError:
            # A killed attempt can leave an empty timing file. Keep this visible.
            peaks[path.name] = None
    if not any(peaks.values()):
        raise ValueError(f"No completed timing for {name}")
    return out, peaks


def run(root, native, target, reserve, *, anchored=False, through=None):
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked(root, native, target, reserve, anchored=anchored, through=through)


def boundaries(cfg, segment, anchored, through):
    """The long experiment keeps the 4M input fixed even at earlier stops."""
    target = cfg["target"]
    if not anchored:
        if through is not None:
            raise ValueError("Use --through with --anchored")
        return range(2 * segment, target + 1, segment)
    stop = target if through is None else through
    if (
        segment != NATIVE
        or target != FULL
        or not MILLION <= stop <= target
        or stop % (2 * NATIVE)
        or cfg["reserve_gb"] < 24
        or digest(STAGED) != STAGED_HASH
        or read(STAGED)["reference_sha256"] != cfg["root"]
    ):
        raise ValueError(
            "Anchored mode requires the published stock and staged controls, "
            "4194304 tokens, at least 24 GB reserve and a 262144-aligned "
            "stop between 1048576 and 4194304"
        )
    return range(4 * NATIVE, stop + 1, 2 * NATIVE)


def check_anchored_builder(native):
    """Catch a different producer before spending hours rebuilding the anchor."""
    from attention_evidence import RUNS, anchor

    published, _ = anchor(RUNS / "research", STAGED, native)
    expected = published["producer"]["implementation"]
    for name, fingerprint in expected["sources"].items():
        if digest(HERE / name) != fingerprint:
            raise ValueError(f"Builder differs from the published anchor in {name}")
    # Match segmented_dense.implementation without loading MLX in the launcher.
    overrides = {
        k: sha256(v.encode()).hexdigest()
        for k, v in os.environ.items()
        if k.startswith("MLX_SDPA_")
        or k in ("MLX_METAL_GPU_ARCH", "MLX_METAL_RUNTIME_COMPILE")
    }
    if overrides != expected["overrides"]:
        raise ValueError("MLX overrides differ from the published anchor")


def check_anchor(report, pairs, stock):
    """Pin all three prompt checks before using the staged million-token root."""
    rows = report["prefixes"]
    if (
        report["method"] != "verified_prefix_decoder"
        or report["control_sha256"] != STAGED_HASH
        or report["native_sha256"] != stock
        or report["identity"] != read(STAGED)["identity"]
        or report["layers_verified"] != 28
        or report["packed_read"] != read(pairs[-1][0])["packed_bytes"]
        or [row["tokens"] for row in rows] != [MILLION, 6 * NATIVE, 4 * NATIVE]
        or any(
            row["predictions"] != 12
            or row["build_sha256"] != digest(build)
            or row["probe_sha256"] != digest(probe)
            for row, (build, probe) in zip(rows, reversed(pairs), strict=True)
        )
    ):
        raise ValueError("Incomplete million-token anchor comparison")


def audit_extension(root, n, native):
    """Check the entire chain before advancing past this archived prefix."""
    # The standalone checker reuses this module's constants and score accounting.
    from attention_evidence import verify

    report = verify(root, n, native=native)
    dest = root / f"attention-{n}.json"
    payload = json.dumps(report, indent=2, allow_nan=False).encode() + b"\n"
    if dest.is_symlink() or dest.exists():
        if dest.is_symlink() or dest.read_bytes() != payload:
            raise ValueError(f"Evidence changed after publication at {n}")
    else:
        pending = root / f".attention-{n}.{uuid4().hex}.new"
        with pending.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(dest)
    return {
        "report": dest.name,
        "sha256": digest(dest),
        "timing_files_complete": report["timing_files_complete"],
        "reader_passed": report["reader_passed"],
        "full_4m_reader_passed": report["full_4m_reader_passed"],
        "build_measurement_conflicts": report["build_measurement_conflicts"],
    }


def check_measurements(result):
    """Preserve progress after interrupted attempts but fail the publication check."""
    if "through" not in result:
        return  # Short, unanchored control run.
    step = 2 * NATIVE
    expected = list(range(MILLION + step, result["through"] + 1, step))
    if [b["tokens"] for b in result["boundaries"]] != expected:
        raise ValueError("Missing anchored boundary")
    for boundary in result["boundaries"]:
        item = boundary.get("evidence")
        n = boundary["tokens"]
        if not item or item["report"] != f"attention-{n}.json":
            raise ValueError(f"Missing evidence for {n}")
        if not item["timing_files_complete"] or not item["reader_passed"]:
            raise ValueError(
                f"Missing timings or reader peak at least 5 GB. See {item['report']}"
            )
        if item["full_4m_reader_passed"] is not (n == FULL):
            raise ValueError(f"Incorrect 4M reader status at {n}")


def locked(root, native, target, reserve, *, anchored=False, through=None):
    segment = read(native)["identity"]["tokens"]
    if (
        not 1024 <= segment <= NATIVE
        or segment % 512
        or not segment < target <= FULL
        or target % segment
        or reserve < 0
    ):
        raise ValueError(
            "Use a whole number of native segments and a nonnegative reserve"
        )
    cfg = {"root": digest(native), "target": target, "reserve_gb": reserve}
    stops = boundaries(cfg, segment, anchored, through)
    if anchored:
        check_anchored_builder(native)
        cfg["staged_sha256"] = STAGED_HASH
    spec = root / "plan.json"
    if spec.exists():
        if read(spec) != cfg:
            raise ValueError("Run settings changed")
        if anchored and any(
            (root / f"seg-{n}.receipt").exists()
            for n in range(stops[-1] + stops.step, FULL + 1, stops.step)
        ):
            raise ValueError("Cannot shorten a completed run")
    elif any(p.name != ".lock" for p in root.iterdir()):
        raise ValueError("Choose an empty output directory")
    else:
        spec.write_text(json.dumps(cfg))
    cache = root / "cache"
    chain = ["--root", native, "--root-sha256", cfg["root"]]
    anchor = native
    pairs = []
    if anchored:
        anchor = STAGED
        chain = ["--root", anchor, "--root-sha256", STAGED_HASH, "--native", native]
    peaks = {}
    results = []
    common = ["--directory", cache, "--extrapolate"]
    for n in stops:

        def step(name, script, *args, n=n, suffix=""):
            output, times = run_step(root, f"{name}-{n}{suffix}", script, args)
            peaks.update(times)
            return output

        build = step(
            "seg" if anchored else "build",
            "segmented_dense",
            *common,
            "--native",
            native,
            "--tokens",
            str(target),
            "--through",
            str(n),
            "--segment",
            str(segment),
            "--reserve-gb",
            str(reserve),
            "--checkpoint-layers",
            "1",
            "--resume",
        )
        if anchored and n == stops[0]:
            # The first export already contains the complete immutable tape.
            proof, times = run_step(
                root, f"inputs-{FULL}", "attention_inputs", ["--directory", cache]
            )
            peaks.update(times)
            if digest(proof) != INPUT_HASH:
                raise ValueError("Unexpected Python source or input archive")
        probe = step(
            "probe" if anchored else "query",
            "packed_probe",
            *common,
            "--build",
            build,
            "--after",
            "--uncached",
            suffix="-after" if anchored else "",
        )
        if anchored and n <= MILLION:
            pairs.append((build, probe))
            if n == MILLION:
                check = step(
                    "prefix-audit",
                    "prefix_audit",
                    *common,
                    "--control",
                    STAGED,
                    "--control-sha256",
                    STAGED_HASH,
                    "--native",
                    native,
                    *(value for pair in pairs for value in ("--pair", *pair)),
                )
                check_anchor(read(check), pairs, cfg["root"])
            continue
        if anchored and n in READBACKS:
            # Check the bytes actually on disk before another export replaces
            # packed.json. Each pass also checks all intermediate segment ends.
            step(
                "readback",
                "history_readback",
                "--directory",
                cache,
                "--build",
                build,
                "--native",
                native,
                "--staged",
                STAGED,
                "--first",
                STAGED.with_name("aligned-full.json"),
                "--base",
                STAGED,
                "--extension",
                STAGED.with_name("million-extension.json"),
            )
        state = root / f"state-{n}"
        audit = step(
            "audit" if anchored else "stock",
            "streamed_reference",
            *common,
            "--direct",
            "--anchor",
            anchor,
            "--checkpoint",
            state,
            "--build",
            build,
            "--probe",
            probe,
            "--reserve-gb",
            str(reserve),
        )
        hidden = step(
            "hidden",
            "hidden_audit",
            "--native",
            native,
            "--checkpoint",
            state,
            "--build",
            build,
            "--reference",
            audit,
            "--require-all",
        )
        chain.extend(["--link", audit, build, probe])
        check = step("chain", "reference_chain", *chain)
        if read(check)["links"][-1]["audit"] != digest(audit):
            raise ValueError("Broken audit chain")
        data = read(hidden)
        if data["sha256"]["reference"] != digest(audit) or data["sha256"][
            "build"
        ] != digest(build):
            raise ValueError("Wrong hidden-row audit")
        results.append(
            summarize(read(build), read(probe), read(audit), data, n - stops.step, n)
        )
        if anchored:
            results[-1]["evidence"] = audit_extension(root, n, native)
        saved = state / "hidden-28.bf16"
        if saved.exists():
            if (
                saved.is_symlink()
                or state.is_symlink()
                or digest(saved) != data["sha256"]["checkpoint"]
            ):
                raise ValueError("Unexpected checkpoint, leaving it in place")
            saved.unlink()
        anchor = audit
    result = {
        "plan": cfg,
        "boundaries": results,
        "peak_bytes_by_attempt": peaks,
        "observed_peak_bytes": max(p for p in peaks.values() if p is not None),
        "observed_execution_peak_bytes": max(
            p
            for k, p in peaks.items()
            if k.startswith(("build-", "query-", "seg-", "probe-")) and p is not None
        ),
        "all_recorded_below_5gb": all(
            p is not None and p < LIMIT for p in peaks.values()
        ),
    }
    if anchored:
        result["through"] = stops[-1]
        result["anchor_tokens"] = MILLION
        result["input_proof_sha256"] = INPUT_HASH
        result["prefix_audit_sha256"] = digest(root / f"prefix-audit-{MILLION}.json")
    temp = root / "summary.new"
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(root / "summary.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--reserve-gb", type=int, default=24)
    p.add_argument(
        "--anchored",
        action="store_true",
        help="Use the published 1M anchor and independently extend it every 262144 tokens",
    )
    p.add_argument(
        "--through",
        type=int,
        help="Stop at an earlier anchored boundary. Raise this value to resume.",
    )
    a = p.parse_args()
    summary = run(
        a.directory.resolve(),
        a.native.resolve(),
        a.tokens,
        a.reserve_gb,
        anchored=a.anchored,
        through=a.through,
    )
    print(summary)
    try:
        check_measurements(summary)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
