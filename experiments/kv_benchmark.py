"""Paired Qwen cache trials at two fixed context lengths."""

import json
import random
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from dense_reference import digest, fingerprint, prepare
from experiment import encode
from footprint import peak_bytes
from kv_rebuild import Session
from native import DEFAULT_MODEL

FIRST, LAST = 65536, 130560
SEED = 265130
COLORS = [
    "blue",
    "red",
    "green",
    "purple",
    "yellow",
    "orange",
    "brown",
    "pink",
    "gray",
    "black",
    "silver",
    "gold",
    "turquoise",
    "teal",
    "white",
    "cyan",
]
CITIES = [
    "London",
    "Paris",
    "Berlin",
    "Rome",
    "Moscow",
    "Boston",
    "Madrid",
    "Chicago",
    "Seattle",
    "Toronto",
    "Tokyo",
    "Sydney",
    "Munich",
    "Dublin",
    "Denver",
    "Vienna",
]


def facts(seed=SEED):
    """One record per equal-width interval, with two shuffled attributes."""
    rng = random.Random(seed)
    keys = rng.sample(range(100000, 1000000), 32)
    rows = []
    for start, stop in ((0, FIRST), (FIRST, LAST)):
        stride = (stop - start) // 16
        for j, (color, city) in enumerate(
            zip(rng.sample(COLORS, 16), rng.sample(CITIES, 16), strict=True)
        ):
            rows.append(
                {
                    "job": f"ZX{keys[len(rows)]}",
                    "position": start + stride * j + stride // 2,
                    "color": color,
                    "city": city,
                }
            )
    return rows


def record(row):
    return (
        f"\n# The assigned color for job {row['job']} is {row['color']}."
        f"\n# The destination city for job {row['job']} is {row['city']}.\n"
    )


def questions(job):
    return {
        "color": (
            f"\n# Question: What is the assigned color for job {job}?"
            f"\n# Answer: The assigned color for job {job} is"
        ),
        "reworded": (
            f"\n# Question: Which shade was picked for {job}?"
            f"\n# Answer: The shade picked for {job} was"
        ),
        "city": (
            f"\n# Question: What is the destination city for job {job}?"
            f"\n# Answer: The destination city for job {job} is"
        ),
    }


def fixture(tok, n, seed=SEED):
    _, ids = prepare(tok, n)
    cases = []
    for row in facts(seed):
        start = row["position"]
        if start >= n:
            continue
        tokens = encode(tok, record(row))
        ids[start : start + len(tokens)] = tokens
        for kind, prompt in questions(row["job"]).items():
            expected = encode(tok, " " + row["city" if kind == "city" else "color"])
            if len(expected) != 1:
                raise ValueError("Expected a single-token answer")
            cases.append((kind, encode(tok, prompt), expected[0]))
    return ids, cases


SPEED = "\n# Given the list of inputs, implement the following function.\ndef sort_elements(items):\n    "


def controls(tok, n, seed):
    """Additional diagnostic questions. The update is new text in the user turn."""
    rng = random.Random(seed + 1)
    missing = encode(tok, " unknown")[0]
    rows = [r for r in facts(seed) if r["position"] < n]
    for row in rng.sample(rows, 8):
        key = row["job"]
        color = rng.choice([c for c in COLORS if c != row["color"]])
        name = f"Ticket {rng.randrange(1000, 9999)}"
        new = f"ZX{rng.randrange(100000, 999999)}"
        if any(r["job"] == new for r in rows):
            raise ValueError("Negative control collides with a real key")
        for kind, identifier, target in (
            ("missing", new, missing),
            ("present", key, encode(tok, " " + row["color"])[0]),
        ):
            yield (
                kind,
                encode(
                    tok,
                    f"\n# Use unknown if no record exists.\n# Question: What color was assigned to {identifier}?\n# Answer: The color for {identifier} is",
                ),
                target,
            )
        yield (
            "update",
            encode(
                tok,
                f"\n# Update: The color for job {key} has changed to {color}.\n# Question: What is the current color of job {key}?\n# Answer: The current color is",
            ),
            encode(tok, " " + color)[0],
        )
        yield (
            "linked",
            encode(
                tok,
                f"\n# {name} refers to job {key}.\n# Question: Which city is the destination for {name}?\n# Answer: The destination city is",
            ),
            encode(tok, " " + row["city"])[0],
        )


def disk_read():
    """Darwin process-attributed disk reads. Cached logical reads can cost zero."""
    import ctypes as ct
    import os

    from footprint import _reader, _UsageV4

    usage = _UsageV4()
    if _reader()(os.getpid(), 4, ct.byref(usage)) != 0:
        raise OSError(ct.get_errno(), "proc_pid_rusage")
    return usage.through_logical_writes[16]


def continuation(s, n):
    # Select pages using only the prompt. No access to teacher targets or their IDs.
    _, total = prepare(s.tok, n + 81)
    prompt = total[n : n + 17].tolist()
    targets = total[n + 17 :].tolist()
    cache, prompt = s.prepare(prompt, len(targets))
    correct = []
    losses = []
    for i, target in enumerate(targets):
        z = s.forward(cache, prompt if i == 0 else [targets[i - 1]]).astype(mx.float32)
        losses.append((mx.logsumexp(z) - z[0, 0, target]).item())
        correct.append(mx.argmax(z).item())
    return {
        "next_ids": correct,
        "hits": sum(a == b for a, b in zip(correct, targets, strict=True)),
        "tokens": len(targets),
        "perplexity": float(np.exp(np.mean(losses))),
    }


def run(directory, mode, n, steps=256, seed=SEED):
    if n not in (FIRST, LAST) or not 2 <= steps <= 384:
        raise ValueError("Use 65536 or 130560 positions and 2–384 output tokens")
    mx.set_cache_limit((145 if mode == "resident" else 16) << 20)
    t = perf_counter()
    s = Session(DEFAULT_MODEL, mode)
    model_s = perf_counter() - t
    ids, cases = fixture(s.tok, n, seed)
    start_disk = disk_read()
    t = perf_counter()
    s.open(directory)
    opened = perf_counter() - t
    if not np.array_equal(ids, s.ids):
        raise ValueError("Session input differs from benchmark")
    open_disk = disk_read() - start_disk
    before = s.archive.bytes_read
    preds = []
    print("ready", mode, n, peak_bytes(), flush=True)
    for kind, prompt, expected in cases + list(controls(s.tok, n, seed)):
        # A distinct caller-supplied key check. Always score the unguarded model, too.
        key_check = None
        if kind in ("missing", "present"):
            key = s.tok.decode(prompt).split(" assigned to ")[1].split("?")[0]
            key_check = s.contains(key)
        t = perf_counter()
        cache, actual = s.prepare(prompt, 1)
        logits = s.forward(cache, actual)
        answer = mx.argmax(logits).item()
        elapsed = perf_counter() - t
        preds.append(
            {
                "kind": kind,
                "key_found": key_check,
                "prompt_sha256": sha256(
                    np.asarray(prompt, dtype="<u4").tobytes()
                ).hexdigest(),
                "expected": expected,
                "token": answer,
                "logits": fingerprint(logits),
                "added": len(actual) - len(prompt),
                "seconds": elapsed,
            }
        )
        del cache, logits
    reads = s.archive.bytes_read - before
    kinds = sorted({p["kind"] for p in preds})
    counts = {
        k: [
            sum(x["token"] == x["expected"] for x in preds if x["kind"] == k),
            sum(x["kind"] == k for x in preds),
        ]
        for k in kinds
    }
    print(counts, peak_bytes(), flush=True)
    code = continuation(s, n)
    print("code", code["hits"], code["perplexity"], flush=True)
    read_start = disk_read()
    out, times, io = s.generate(encode(s.tok, SPEED), steps, stop=False)
    actual_io = disk_read() - read_start
    return {
        "mode": mode,
        "forced_steps": True,
        "tokens": n,
        "seed": seed,
        "steps": steps,
        "model_s": model_s,
        "setup_s": opened,
        "input_sha256": sha256(ids.tobytes()).hexdigest(),
        "manifest_sha256": digest(directory / "manifest.json"),
        "tape_bytes": len(s.tape.data),
        "weights_sha256": digest(DEFAULT_MODEL / "model.safetensors"),
        "kv_disk_bytes": n * 28672,
        "peak_bytes": peak_bytes(),
        "peak_mlx": mx.get_peak_memory(),
        "setup_disk_read_bytes": open_disk,
        "setup_logical_kv_bytes": n * 28672 + before,
        "qa_reads": reads,
        "qa_p50_s": median(p["seconds"] for p in preds),
        "qa_p95_s": float(np.percentile([p["seconds"] for p in preds], 95)),
        "counts": counts,
        "answers": preds,
        "code": code,
        "stream": out,
        "first_s": times[0],
        "decode_tps": (len(out) - 1) / (times[-1] - times[0]),
        "first_eos": out.index(151643) + 1 if 151643 in out else None,
        "seconds": times[-1],
        "kv_file_bytes_read": io,
        "generation_disk_read_bytes": actual_io,
        "step_p95_s": float(np.percentile(np.diff(times), 95)),
    }


def build(directory, n, seed):
    mx.set_cache_limit(16 << 20)
    s = Session(DEFAULT_MODEL)
    ids, _ = fixture(s.tok, n, seed)
    t = perf_counter()
    s.ingest_ids(ids)
    s.save_session(directory)
    return {
        "tokens": n,
        "seed": seed,
        "seconds": perf_counter() - t,
        "peak_bytes": peak_bytes(),
        "peak_mlx": mx.get_peak_memory(),
        "kv_disk_bytes": n * 28672,
        "manifest_sha256": digest(directory / "manifest.json"),
    }


def compare(base, result):
    for field in (
        "tokens",
        "seed",
        "input_sha256",
        "manifest_sha256",
        "weights_sha256",
        "steps",
    ):
        if base[field] != result[field]:
            raise ValueError(f"Incompatible reports: {field}")
    pairs = list(zip(base["answers"], result["answers"], strict=True))
    if any(
        a[k] != b[k] for a, b in pairs for k in ("kind", "expected", "prompt_sha256")
    ):
        raise ValueError("Unpaired questions")
    return {
        "questions": len(pairs),
        "greedy_matches": sum(a["token"] == b["token"] for a, b in pairs),
        "logit_matches": sum(a["logits"] == b["logits"] for a, b in pairs),
        "lost_correct": sum(
            a["token"] == a["expected"] != b["token"] for a, b in pairs
        ),
        "gained_correct": sum(
            b["token"] == a["expected"] != a["token"] for a, b in pairs
        ),
        "code_agreement": sum(
            a == b
            for a, b in zip(
                base["code"]["next_ids"], result["code"]["next_ids"], strict=True
            )
        ),
        "common_generated_prefix": next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(base["stream"], result["stream"], strict=True)
                )
                if a != b
            ),
            base["steps"],
        ),
    }


def stress(directory, mode, n, seed):
    """Frozen extra prompts. Use only the question to select evidence."""
    mx.set_cache_limit(16 << 20)
    s = Session(DEFAULT_MODEL, mode).open(directory)
    ids, _ = fixture(s.tok, n, seed)
    if not np.array_equal(s.ids, ids):
        raise ValueError("Wrong fixture")
    rows = [r for r in facts(seed) if r["position"] < n]
    rng = random.Random(seed + 37)
    outputs = []
    for row in rng.sample(rows, 8):
        key = row["job"]
        other = rng.choice(
            [r for r in rows if r["color"] != row["color"] and r["city"] != row["city"]]
        )
        names = [key, other["job"]]
        rng.shuffle(names)
        prompt = f"\n# Question: Between jobs {names[0]} and {names[1]}, what color belongs to the one bound for {row['city']}?\n# Answer: The color is"
        reformatted = f"\n# Question: Which color was picked for job {key[:2]}-{key[2:]} (ignore the hyphen)?\n# Answer: The color is"
        for kind, text in (("two_records", prompt), ("hyphen", reformatted)):
            q = encode(s.tok, text)
            out, _, _ = s.generate(q, 1)
            outputs.append(
                {
                    "kind": kind,
                    "expected": encode(s.tok, " " + row["color"])[0],
                    "token": out[0],
                    "prompt_sha256": sha256(text.encode()).hexdigest(),
                }
            )
    # Transfer check, added after tuning the above templates. Reverse the
    # lookup direction and ask for an unrecorded field on an existing key.
    rng = random.Random(seed + 91)
    for row in rng.sample(rows, 8):
        other = rng.choice(
            [r for r in rows if r["color"] != row["color"] and r["city"] != row["city"]]
        )
        names = [row["job"], other["job"]]
        rng.shuffle(names)
        for kind, text, label in (
            (
                "reverse",
                f"\n# Jobs {names[0]} and {names[1]} have different destinations. Where is the {row['color']} one going?\n# Destination city:",
                row["city"],
            ),
            (
                "absent_field",
                f"\n# Use unknown for missing information. Who drives the truck for job {row['job']}?\n# Driver:",
                "unknown",
            ),
        ):
            expected = encode(s.tok, " " + label)
            if len(expected) != 1:
                raise ValueError("Expected single-token answer")
            out, _, _ = s.generate(encode(s.tok, text), 1)
            outputs.append(
                {
                    "kind": kind,
                    "expected": expected[0],
                    "token": out[0],
                    "prompt_sha256": sha256(text.encode()).hexdigest(),
                }
            )
    # Explicit caller-provided literals. Keep this separate from raw QA.
    evidence = []
    for row in rows:
        for field in ("city", "color", "driver"):
            lines = s.evidence(row["job"], field)
            target = [line for line in record(row).splitlines() if field in line]
            evidence.append(
                {"field": field, "lines": len(lines), "matched": lines == target}
            )
    return {
        "mode": mode,
        "seed": seed,
        "tokens": n,
        "manifest_sha256": digest(directory / "manifest.json"),
        "answers": outputs,
        "evidence": evidence,
    }


def benchmark(args):
    """Isolate MLX state, process memory peaks and setup phases across trials."""
    import subprocess
    import sys

    if not 2 <= args.steps <= 384:
        raise ValueError("Use 2–384 generation steps")
    root = args.directory / f"{args.context}-{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    report = {}
    modes = list(dict.fromkeys(["stock", *args.modes]))
    if not (root / "session").exists():
        modes.insert(0, "build")
    for mode in modes:
        if mode == "resident":
            from resident_kv import FILE

            if not (root / "session" / FILE).exists():
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("kv_rebuild.py")),
                        "pack",
                        str(root / "session"),
                    ],
                    check=True,
                )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(root),
                mode,
                str(args.context),
                str(args.steps),
                str(args.seed),
            ],
            check=True,
        )
        item = json.loads((root / (mode + ".json")).read_bytes())
        if mode != "build":
            if mode == "stock":
                base = item
            report[mode] = compare(base, item)
            print(mode, report[mode], flush=True)
    if args.stress:
        for mode in modes:
            if mode != "build":
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        str(root),
                        "stress-" + mode,
                        str(args.context),
                        str(args.steps),
                        str(args.seed),
                    ],
                    check=True,
                )
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(root)
    return root


def checks(stock, fast):
    """Practical smoke test. Passing does not imply full-attention equivalence."""
    paired = compare(stock, fast)
    n = fast["tokens"]
    if n not in (FIRST, LAST) or stock["mode"] != "stock" or fast["mode"] != "grounded":
        raise ValueError("Expected paired stock and grounded ladder results")
    answers = fast["answers"]
    keys = [a for a in answers if a["kind"] in ("present", "missing")]
    core = [a for a in answers if a["kind"] in ("color", "reworded", "city")]
    return {
        "all_original_facts": len(core) == (48 if n == FIRST else 96)
        and all(a["token"] == a["expected"] for a in core),
        "literal_key_check": all(
            sum(a["kind"] == kind for a in keys) == 8 for kind in ("missing", "present")
        )
        and all(a["key_found"] is (a["kind"] == "present") for a in keys),
        "no_lost_correct": paired["lost_correct"] == 0,
        "throughput": fast["steps"] >= 256 and fast["decode_tps"] >= 10,
        "reader_peak": fast["peak_bytes"] < 5_000_000_000,
        "warm_first": fast["first_s"] < 2,
        "file_reads": fast["kv_file_bytes_read"] < 500_000_000,
    }


def ladder(args):
    if "grounded" not in args.modes or args.steps < 256 or args.context != FIRST:
        raise ValueError(
            "The ladder starts at 65536 and requires grounded mode and at least 256 generation steps"
        )
    for n in (FIRST, LAST):
        args.context = n
        root = benchmark(args)
        status = checks(
            *(
                json.loads((root / f"{m}.json").read_bytes())
                for m in ("stock", "grounded")
            )
        )
        print(n, status, flush=True)
        if not all(status.values()):
            raise SystemExit(f"Review failed checks at {n} before continuing")


if __name__ == "__main__":
    import sys

    _, directory, mode, n, steps, seed = sys.argv
    root = Path(directory)
    session = root / "session"
    if mode.startswith("stress-"):
        result = stress(session, mode.removeprefix("stress-"), int(n), int(seed))
    elif mode == "build":
        result = build(session, int(n), int(seed))
    else:
        result = run(session, mode, int(n), int(steps), int(seed))
        print(
            f"{mode}: {result['peak_bytes'] / 1e9:.2f} GB peak, {result['first_s']:.3f} s first, {result['decode_tps']:.2f} tok/s",
            flush=True,
        )
    (root / (mode + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
