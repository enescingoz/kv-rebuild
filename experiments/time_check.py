"""Verify private time-limited prompts and prepare a matched all-dates control."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from cited_reader import prompt
from contrast_memory_eval import digest, stream
from longmemeval import DATA_SHA
from native import DEFAULT_MODEL
from time_pack import inputs, sample, scripts
from time_scope import visible
from turn_calendar import timestamp


def fingerprint(obj):
    return sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def chat_id(case):
    if not case["records"]:
        return None
    return fingerprint(prompt(case["records"], case["date"], case["question"]))


def checked_pack(pack, manifest):
    data = json.loads(pack.read_bytes())
    report = json.loads(manifest.read_bytes())
    if (
        data["scripts"] != scripts()
        or data["data"] != DATA_SHA
        or any(data[k] != report[k] for k in ("data", "scripts", "tokenizer"))
        or report["pack"] != digest(pack)
        or report["rows"] != 500
        or len(data["samples"]) != 500
    ):
        raise ValueError("Wrong pack, scripts or manifest")
    return data


def compare(tok, case, question, date, dates, sessions):
    """Change every excluded body and rerun the entire pipeline including the tape."""
    allowed = set(visible(dates, date))
    decoy = [{"role": "user", "content": (question + " ") * 10}]
    rebuilt = sample(
        tok,
        question,
        date,
        dates,
        [s if i in allowed else decoy for i, s in enumerate(sessions)],
    )
    if fingerprint(rebuilt) != fingerprint(case):
        raise ValueError("Prompt, ranking or source changed in the decoy control")
    future = len(dates) - len(allowed)
    if not future:
        return 0, None, False
    # Only the search horizon is changed. Restore the real date before prompting.
    control = sample(tok, question, max(dates, key=timestamp), dates, sessions)
    control["date"] = date
    if chat_id(case) == chat_id(control):
        # Rank can change the compact tape layout even when presentation
        # order and all source turns are identical. Each span was checked
        # against its own tape in sample().
        def provenance(item):
            return (
                sorted(item["hits"]),
                [{k: v for k, v in r.items() if k != "span"} for r in item["records"]],
            )

        if provenance(case) != provenance(control):
            raise ValueError("Same prompt but ambiguous source mapping")
        return future, None, case["hits"] != control["hits"]
    return future, control, False


def audit(a):
    if (
        not a.controls.name.endswith(".reader-pack.json")
        or a.controls.exists()
        or a.controls == a.out
        or a.out.exists()
        or digest(a.data) != DATA_SHA
    ):
        raise ValueError("Use pinned data and two unused output paths")
    start = perf_counter()
    data = checked_pack(a.pack, a.manifest)
    if data["tokenizer"] != digest(a.tokenizer):
        raise ValueError("Mismatched tokenizer")
    tok = Tokenizer.from_file(str(a.tokenizer))
    changed = {}
    future = affected = skips = reordered = 0
    for i, (row, case) in enumerate(zip(stream(a.data), data["samples"], strict=True)):
        late, control, moved = compare(tok, case, *inputs(row))
        future += late
        reordered += moved
        affected += bool(late)
        if control is not None:
            changed[str(i)] = control
            skips += not case["records"]
        if (i + 1) % 50 == 0:
            print(i + 1, len(changed), flush=True)
    with a.controls.open("x") as f:
        json.dump(changed, f, ensure_ascii=False)
    return {
        "pack": digest(a.pack),
        "script": digest(Path(__file__)),
        "controls": digest(a.controls),
        "reconstructed": len(data["samples"]),
        "decoy_sessions": future,
        "affected_histories": affected,
        "changed_chats": len(changed),
        "reordered_same_chat": reordered,
        "newly_available": skips,
        "seconds": perf_counter() - start,
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_MODEL / "tokenizer.json")
    for k in ("data", "pack", "manifest", "controls", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    result = audit(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
