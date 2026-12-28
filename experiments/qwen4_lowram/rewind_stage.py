"""Export a midpoint in one process. Check the file and generate in another."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .history import LAYERS, save_json, sha
from .rewind import GDN
from .rewind_chat import load_reply
from .rewind_report import REFERENCES, ROOT, audit_stage
from .weights import digest


def signatures(tape):
    d = tape.tensors
    rows = [d[f"anchor.{i}.{j}"] for i in GDN for j in range(4 if i == 1 else 2)]
    rows += [d[f"{k}.{i}"] for i in LAYERS for k in ("k", "v", "index", "pool")]
    return [digest(x) for x in rows]


def probe(args, case):
    ref = json.loads((ROOT / REFERENCES[case]).read_bytes())
    prefix = SimpleNamespace(root=args.root, n=ref["prefix"])
    folder = args.work / case
    obs = json.loads((folder / "observed.json").read_bytes())
    cut = obs["steps"] // 2
    steps = ref["results"][obs["turn"]]["steps"]

    def cli(*options):
        output = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "qwen4_lowram.rewind_chat",
                "--model",
                str(args.model),
                "--root",
                str(args.root),
                "--at",
                str(prefix.n),
                *options,
            ]
        )
        return json.loads(output.splitlines()[-1])

    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        dest = Path(tmp) / "point"
        info = cli(
            "--from",
            str(folder),
            "--after",
            str(cut),
            "--extract",
            "--output",
            str(dest),
        )
        actual = load_reply(prefix, dest)
        target = load_reply(prefix, folder)
        width = steps[cut]["offset"] - prefix.n
        hashes = signatures(actual)
        if (
            actual.length != 0
            or actual.anchor != steps[cut]["offset"]
            or actual.ids != target.ids[: width + 1]
            or actual.ids[-1] != steps[cut]["token"]
            or hashes != obs["states"][cut]
        ):
            raise ArithmeticError(
                "Wrong state, pending token or future tokens at export"
            )
        data_bytes = sum(x.nbytes for x in actual.tensors.values())
        del actual, target
        result = cli("--from", str(dest), "--after", "0", "--limit", "8")
    return {
        "case": case,
        "cut": cut,
        "tape_sha256": obs["checksum"],
        "steps": obs["steps"],
        "state_hashes_sha256": sha(json.dumps(obs["states"]).encode()),
        "tensors_matched": len(hashes),
        "stored_ids": width + 1,
        "payload_bytes": data_bytes,
        "extract": info,
        "continuation": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    if args.output.exists():
        p.error("Choose a new output file")
    results = {}
    for case in REFERENCES:
        report = json.loads((args.work / f"{case}-report.json").read_bytes())
        results[case] = probe(args, case)
        print(case, audit_stage(report, results[case]), flush=True)
    save_json(args.output, results)


if __name__ == "__main__":
    main()
