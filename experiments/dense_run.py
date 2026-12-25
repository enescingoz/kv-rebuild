"""Build, query and independently check a packed Qwen prefix on macOS."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from statistics import median
from uuid import uuid4

HERE = Path(__file__).resolve().parent
LIMIT = 5_000_000_000
FULL = 4194304
NATIVE = 131072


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
    source = HERE / (script + ".py")
    key = {"source": digest(source), "args": list(map(str, args))}
    if receipt.exists():
        recorded = read(receipt)
        timing = root / recorded["time"]
        if timing.parent != root or recorded != dict(
            key, result=digest(out), time=timing.name, timing=digest(timing)
        ):
            raise ValueError(f"{name} changed after completion")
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
        tmp.replace(out)
        record = receipt.with_suffix(".new")
        record.write_text(
            json.dumps(
                dict(key, result=digest(out), time=timing.name, timing=digest(timing))
            )
        )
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


def run(root, native, target, reserve):
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked(root, native, target, reserve)


def locked(root, native, target, reserve):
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
    spec = root / "plan.json"
    if spec.exists():
        if read(spec) != cfg:
            raise ValueError("Run settings changed")
    elif any(p.name != ".lock" for p in root.iterdir()):
        raise ValueError("Choose an empty output directory")
    else:
        spec.write_text(json.dumps(cfg))
    cache = root / "cache"
    chain = ["--root", native, "--root-sha256", cfg["root"]]
    anchor = native
    peaks = {}
    results = []
    common = ["--directory", cache, "--extrapolate"]
    for n in range(segment * 2, target + 1, segment):

        def step(name, script, *args, n=n):
            output, times = run_step(root, f"{name}-{n}", script, args)
            peaks.update(times)
            return output

        build = step(
            "build",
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
        probe = step(
            "query", "packed_probe", *common, "--build", build, "--after", "--uncached"
        )
        state = root / f"state-{n}"
        audit = step(
            "stock",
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
            summarize(read(build), read(probe), read(audit), data, n - segment, n)
        )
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
            if k.startswith(("build-", "query-")) and p is not None
        ),
        "all_recorded_below_5gb": all(
            p is not None and p < LIMIT for p in peaks.values()
        ),
    }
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
    a = p.parse_args()
    print(run(a.directory.resolve(), a.native.resolve(), a.tokens, a.reserve_gb))
