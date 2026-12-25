"""Check complete answer/refusal pairs on fixed PFaithBench histories without training."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from check_seek import save_progress
from contrast_memory_eval import digest
from evidence_probe import allow, answer
from memory_qa import units
from quoted_reports import PIN
from time_check import fingerprint

FILES = {
    "squad": [
        "11dd0ded87e9317775f585d9a1f9ad4ff600d08f158b5b97e993b8f1bac678b6",
        "cfd75b8199b14540e4282c9e990dc894c0be45043efdff65cc96b811ad8277ec",
    ],
    "hotpotqa_2wiki": [
        "c53bc225bf1fa89c19054b17c84bcfe6fc4dcb8be0b9840f4ff72196d6cdbedb",
        "fb30c5975c578acb6394109bace34e288fc1e648885ee95c3de061190d511bb1",
    ],
}
POLICIES = ("direct", "enough", "both", "contrast")


def read(folder, name, count):
    import duckdb

    pairs = {}
    with duckdb.connect(
        config={
            "threads": 1,
            "memory_limit": "128MB",
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
    ) as cx:
        for j, suffix in enumerate(("sufficient", "insufficient")):
            path = folder / f"{name}_{suffix}.parquet"
            if digest(path) != FILES[name][j]:
                raise ValueError("Use pinned PFaithBench data")
            table = cx.read_parquet(str(path))
            for msg, info, labels in table.project(
                "prompt,extra_info,reward_model"
            ).fetchall():
                q = info["question"]
                tag = info["pair_id"]
                body = msg[1]["content"]
                opening = "Question: " + q + "\n<context>"
                if not body.startswith(opening) or not body.endswith("</context>"):
                    raise ValueError("Unknown evidence format")
                evidence = body[len(opening) : -len("</context>")].strip()
                item = pairs.setdefault(
                    tag,
                    {
                        "id": tag,
                        "question": q,
                        "targets": labels["ground_truth"],
                        "contexts": [],
                    },
                )
                if item["question"] != q or len(item["contexts"]) != j or not evidence:
                    raise ValueError("Unpaired question")
                item["contexts"].append(evidence)
    selected = sorted(
        pairs.values(),
        key=lambda x: sha256(("kv-rebuild-v1/" + str(x["id"])).encode()).digest(),
    )[:count]
    if len(selected) != count or any(
        len(set(row["contexts"])) != 2 for row in selected
    ):
        raise ValueError("Need distinct paired examples")
    return selected


def evaluate(items, pred, policy):
    tally = Counter()
    for row in items:
        left, right = [
            pred[fingerprint([row["question"], body])] for body in row["contexts"]
        ]

        def attempted(p):
            return (
                bool(units(p["reply"]))
                and units(p["reply"]) != ["unknown"]
                and not p["clipped"]
            )

        gold = {tuple(units(x)) for x in row["targets"] if units(x)}
        correct = attempted(left) and tuple(units(left["reply"])) in gold
        accept = allow(left, policy)
        withhold = not allow(right, policy)
        unknown = bool(units(right["reply"]) == ["unknown"] and not right["clipped"])
        passed = correct and accept and (withhold or unknown)
        tally.update(
            pairs=1,
            positive_answers=int(accept and attempted(left)),
            exact=int(correct and accept),
            lost_correct=int(correct and not accept),
            rejected_supported=int(not accept),
            rejected_missing=int(withhold),
            guesses=int(attempted(right) and not withhold),
            reader_unknown=int(unknown),
            malformed_missing=int(not unknown and not attempted(right)),
            clipped=sum(int(p["clipped"]) for p in (left, right)),
            non_binary=sum(p["other"] for p in (left, right)),
            passed=int(passed),
        )
    return dict(tally)


def run(a):
    import mlx.core as mx
    from mlx_lm import load

    mx.set_default_device(mx.cpu if a.cpu else mx.gpu)
    mx.set_cache_limit(16 << 20)
    items = {name: read(a.folder, name, a.pairs) for name in FILES}
    jobs = {}
    for rows in items.values():
        for item in rows:
            for body in item["contexts"]:
                x = [item["question"], body]
                jobs[fingerprint(x)] = x
    if len(jobs) != 4 * a.pairs:
        raise ValueError("Duplicate input")
    weights = {
        p.name: digest(p)
        for p in sorted(a.reader.iterdir())
        if p.suffix in (".json", ".jinja", ".safetensors")
    }
    if weights != json.loads(PIN.read_bytes())["sha256"]["reader"]:
        raise ValueError("Different reader")
    key = {
        "model": weights,
        "pairs": a.pairs,
        "cpu": a.cpu,
        "inputs": fingerprint(sorted(jobs)),
        "datasets": FILES,
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("evidence_probe", "probe_pairs", "memory_qa")
        },
        "runtime": {
            k: version(k)
            for k in ("duckdb", "mlx", "mlx-lm", "transformers", "tokenizers")
        },
    }
    private = a.out.with_suffix(".progress.json")
    state = (
        json.loads(private.read_bytes())
        if private.exists()
        else {"key": key, "rows": {}, "peak_mlx_bytes": 0}
    )
    if state["key"] != key or not set(state["rows"]) <= set(jobs):
        raise ValueError("Changed input")
    if a.preflight:
        return {"inputs": key, "prompts": len(jobs)}
    reader = load(str(a.reader))
    preds = state["rows"]
    for k in sorted(jobs):
        if k in preds:
            continue
        start = perf_counter()
        row = answer(reader, *jobs[k])
        preds[k] = dict(**row, seconds=perf_counter() - start)
        state["peak_mlx_bytes"] = max(state["peak_mlx_bytes"], mx.get_peak_memory())
        save_progress(private, state)
        print(len(preds), len(jobs), round(preds[k]["seconds"], 2), flush=True)
    return {
        "inputs": key,
        "peak_mlx_bytes": state["peak_mlx_bytes"],
        "outputs": fingerprint(
            {k: [v["reply"], v["clipped"], v["margins"]] for k, v in preds.items()}
        ),
        "median_s": median(v["seconds"] for v in preds.values()),
        "scores": {
            n: {p: evaluate(rows, preds, p) for p in POLICIES}
            for n, rows in items.items()
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "reader", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--pairs", type=int, default=32)
    a = p.parse_args()
    if a.out.exists() or not 1 <= a.pairs <= 762:
        p.error("Use a new path and a valid number of pairs")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
