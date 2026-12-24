"""Require a grounded answer and a refusal on nearly identical conversations."""

import argparse
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median

from check_seek import save_progress
from contrast_memory_eval import digest
from evidence_notes import MODES, decode, demonstration, generate, prompt
from memory_qa import units
from time_check import fingerprint
from turn_calendar import timestamp

SOURCE = Path(__file__).resolve().parents[1] / "runs/research/retry-4b.json"
KINDS = ("update", "total", "interval")


def twins(item):
    records = item["records"]
    changed = item["remove"]
    if (
        not 6 <= len(records) <= 8
        or item["kind"] not in KINDS
        or not 1 <= changed <= len(records)
        or not item["replacement"].strip()
        or item["replacement"] == records[changed - 1]["text"]
        or timestamp(item["date"]) < max(timestamp(r["date"]) for r in records)
    ):
        raise ValueError("Bad conversation or altered excerpt")
    original = []
    for i, record in enumerate(records):
        if record["role"] not in ("user", "assistant") or not record["text"].strip():
            raise ValueError("Bad record")
        original.append(
            {
                "session": i,
                "date": record["date"],
                "role": record["role"],
                "text": record["text"],
            }
        )
    altered = original.copy()
    altered[changed - 1] = dict(original[changed - 1], text=item["replacement"])
    return [
        {"records": rows, "date": item["date"], "question": item["question"]}
        for rows in (original, altered)
    ]


def requests(items):
    for i, item in enumerate(items):
        for absent, sample in enumerate(twins(item)):
            for mode in MODES:
                chat = prompt(
                    sample, range(len(sample["records"])), mode, examples=True
                )
                yield fingerprint(chat), i, absent, mode, chat


def measure(items, answers, mode):
    examples = {
        r["content"]
        for r in demonstration(mode)
        if r["role"] == "assistant" and r["content"] != "Unknown"
    }
    counts = Counter(
        dict.fromkeys(
            (
                "cases",
                "answer",
                "grounded",
                "unknown_when_missing",
                "pairs",
                "invalid",
                "truncated",
                "guesses",
                "example_copies",
            ),
            0,
        )
    )
    kinds = {k: 0 for k in KINDS}
    times = []
    for i, item in enumerate(items):
        sources = item["sources"]
        if (
            not units(item["answer"])
            or sources != sorted(set(sources))
            or item["remove"] not in sources
            or min(sources) < 1
            or max(sources) > len(item["records"])
        ):
            raise ValueError("Invalid expected answer or citation")
        valid = []
        for absent, sample in enumerate(twins(item)):
            rec = sample["records"]
            pred = answers[i, absent, mode]
            status, value, ids = decode(
                pred["reply"], pred["truncated"], rec, range(len(rec)), mode
            )
            times.append(pred["seconds"])
            counts["invalid"] += int(status == "invalid")
            counts["truncated"] += int(pred["truncated"])
            counts["example_copies"] += int(pred["reply"].strip() in examples)
            if absent:
                counts["guesses"] += int(status == "answered")
                counts["unknown_when_missing"] += int(status == "unknown")
                valid.append(status == "unknown")
            else:
                exact = status == "answered" and units(value) == units(item["answer"])
                grounded = exact and sorted(j + 1 for j in ids) == sources
                counts["answer"] += int(exact)
                counts["grounded"] += int(grounded)
                valid.append(grounded)
        counts["cases"] += 1
        counts["pairs"] += int(all(valid))
        kinds[item["kind"]] += int(all(valid))
    return {**counts, "passed_by_kind": kinds, "median_s": median(times)}


def run(a):
    import mlx.core as mx
    from mlx_lm import load

    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors")
    }
    if weights != json.loads(SOURCE.read_bytes())["sha256"]["reader"]:
        raise ValueError("Use the pinned Qwen3-4B model")
    key = {
        "model": weights,
        "data": digest(a.fixtures),
        "runtime": {
            k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
        "scripts": {
            s: digest(Path(__file__).with_name(s + ".py"))
            for s in (
                "notes_twins",
                "evidence_notes",
                "memory_qa",
                "cited_reader",
                "turn_calendar",
            )
        },
    }
    items = json.loads(a.fixtures.read_bytes())
    jobs = sorted(requests(items))
    if len({r[0] for r in jobs}) != len(jobs) or not jobs:
        raise ValueError("Empty or duplicate prompts")
    private = a.out.with_suffix(".progress.json")
    state = (
        json.loads(private.read_bytes())
        if private.exists()
        else {"key": key, "replies": {}, "peak_mlx": 0}
    )
    if state["key"] != key or not set(state["replies"]) <= {r[0] for r in jobs}:
        raise ValueError("Inputs changed")
    mx.set_cache_limit(16 << 20)
    model = None
    results = {}
    for k, i, absent, mode, chat in jobs:
        if k not in state["replies"]:
            if model is None:
                model = load(str(a.reader))
            state["replies"][k] = generate(model, chat)
            state["peak_mlx"] = max(state["peak_mlx"], mx.get_peak_memory())
            save_progress(private, state)
            print(len(state["replies"]), len(jobs), flush=True)
        results[i, absent, mode] = state["replies"][k]
    signature = fingerprint(
        [
            (k, state["replies"][k]["reply"], state["replies"][k]["truncated"])
            for k, *_ in jobs
        ]
    )
    if digest(a.fixtures) != key["data"]:
        raise ValueError("Input changed during inference")
    return {
        "inputs": key,
        "prompts": len(jobs),
        "outputs": signature,
        "peak_mlx_bytes": state["peak_mlx"],
        "scores": {m: measure(items, results, m) for m in MODES},
    }


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("reader", "fixtures", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or a.out.suffix != ".json":
        parser.error("Use a new JSON path")
    report = run(a)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["scores"])
