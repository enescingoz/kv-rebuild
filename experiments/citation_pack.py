"""Rebuild numbered evidence from lossless archives. Keep the resulting file private."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

import cited_reader
from dense_reference import digest
from longmemeval import DATA_SHA, groups
from native import DEFAULT_MODEL


def prepare(args):
    ranks = json.loads(args.rankings.read_bytes())
    if (
        digest(args.data) != DATA_SHA
        or not ranks["complete"]
        or ranks["sha256"]["dataset"] != DATA_SHA
        or digest(args.model / "tokenizer.json") != ranks["sha256"]["tokenizer"]
    ):
        raise ValueError("Use pinned LongMemEval-S, tokenizer and complete rankings")
    rows = json.loads(args.data.read_bytes())
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    samples = []
    for j, (tape, spans, _, tests) in enumerate(groups(rows, tok)):
        if sha256(tape.data).hexdigest() != ranks["archives"][j]["tape_sha256"]:
            raise ValueError("Different archive")
        for i, lo, hi in tests:
            row = rows[i]
            q = ranks["queries"][i]
            if q["row"] != i or i != len(samples):
                raise ValueError("Questions out of order")
            records = cited_reader.select(
                tape,
                tok,
                spans[lo:hi],
                row["haystack_dates"],
                row["haystack_sessions"],
                q["methods"]["fused"]["sessions"],
                row["question"],
            )
            samples.append(
                {
                    "question": row["question"],
                    "date": row["question_date"],
                    "archive": j,
                    "records": records,
                }
            )
        print("archive", j + 1, len(samples), flush=True)
    if len(samples) != len(rows) or len(samples) != len(ranks["queries"]):
        raise ValueError("Missing questions")
    return {
        "dataset": DATA_SHA,
        "rankings": digest(args.rankings),
        "samples": samples,
        "pack_code": digest(Path(__file__)),
        "selection_code": digest(Path(cited_reader.__file__)),
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "rankings", "pack"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    cli = p.parse_args()
    if cli.pack.exists():
        p.error("Choose a new private path")
    output = prepare(cli)
    with cli.pack.open("x") as f:
        json.dump(output, f)
    print(sum(len(r["records"]) for r in output["samples"]), "verified excerpts")
