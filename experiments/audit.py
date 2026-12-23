"""Ask a separate query process about a saved stream. No grading labels go to query.py."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiment import probes
from native import DEFAULT_MODEL


def prompts(rows):
    for r in rows:
        yield r, "question", r.prompt()
        yield r, "completion", r.prefix()
        yield r, "paraphrase", f"\nWhat six digits unlock {r.label}?\nAnswer: "
        yield (
            r,
            "argument",
            (
                f"\nUse the access code for {r.label}.\n"
                f'{{"tool":"unlock","name":"{r.label}","access_code":"'
            ),
        )


def check(args, drop):
    # Each process sees only the path to local weights, a 56-tensor KV file
    # and the same set of prompts. The grader owns all expected values.
    cases = list(prompts(probes(args.tokens, args.seed, args.probes)))
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("query.py")),
        str(args.snapshot),
        "--model",
        str(args.model),
    ]
    if drop:
        cmd.append("--drop-spans")
    feed = "".join(json.dumps(prompt) + "\n" for _, _, prompt in cases)
    answers = subprocess.check_output(cmd, input=feed, text=True).splitlines()
    results = []
    for line, (r, kind, prompt) in zip(answers, cases, strict=True):
        reply = json.loads(line)
        if reply["prompt"] != prompt:
            raise ValueError("Prompt mismatch")
        results.append(
            {
                "label": r.label,
                "style": kind,
                "actual": reply["reply"],
                "expected": r.value,
                "correct": reply["reply"] == r.value,
            }
        )
    return {
        "drop_spans": drop,
        "positions": reply["cached_positions"],
        "kv_bytes": reply["bytes"],
        "scores": {
            kind: sum(x["correct"] for x in results if x["style"] == kind)
            for kind in dict.fromkeys(x["style"] for x in results)
        },
        "per_style": args.probes,
        "results": results,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument(
        "--json", action="store_true", help="Include all predictions in JSON format"
    )
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--tokens", type=int, default=4194304)
    ap.add_argument("--probes", type=int, default=5, choices=range(1, 17))
    args = ap.parse_args()
    if not args.snapshot.is_file():
        ap.error("Generate a local KV file first with experiment.py --save PATH")
    result = {
        "seed": args.seed,
        "tokens": args.tokens,
        "snapshot_bytes": args.snapshot.stat().st_size,
        "intact": check(args, False),
        "ablated": check(args, True),
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{'Prompt':<22} {'Saved KV':>11} {'Spans removed':>16}")
        for name, score in result["intact"]["scores"].items():
            kept = f"{score}/{args.probes}"
            removed = f"{result['ablated']['scores'][name]}/{args.probes}"
            print(f"{name:<22} {kept:>11} {removed:>16}")
