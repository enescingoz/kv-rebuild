"""Choose the five best MiniLM-scored excerpts before generation."""

import argparse
import json
import os
from pathlib import Path

from citation_audit import digest, source_key
from message_neural import combine, relevance
from message_rank import rank


def select(records, hits, question, scores, limit=5):
    if len(records) < limit or limit < 1 or len(records) != len(scores):
        raise ValueError("Expected one score per message")
    if any(r["session"] not in hits for r in records) or len(
        {source_key(r) for r in records}
    ) != len(records):
        raise ValueError("Repeated excerpt or foreign session")
    lexical = rank(records, hits, question, overlap_only=True)
    order, _ = combine(lexical, scores)
    return [records[i] for i in sorted(order[:limit])]


def live(ranker, records, hits, question, limit=5):
    return select(records, hits, question, relevance(ranker, records, question), limit)


def run(a):
    pack = json.loads(a.pack.read_bytes())
    scores = json.loads(a.progress.read_bytes())
    control = json.loads(a.audit.read_bytes())["sha256"]
    ranks = json.loads(a.rankings.read_bytes())
    expected = {
        k: control[k]
        for k in ("pack", "rankings", "minilm", "tokenizer", "script", "semantic")
    }
    if (
        "shortlist" in pack
        or digest(a.pack) != expected["pack"]
        or scores["inputs"] != expected
        or len(scores["scores"]) != 500
        or digest(a.rankings) != expected["rankings"]
        or pack["rankings"] != expected["rankings"]
        or expected["script"] != digest(Path(__file__).with_name("message_neural.py"))
        or not ranks["complete"]
        or pack["dataset"] != control["data"]
    ):
        raise ValueError("Mismatched pack, ranking or MiniLM scores")
    samples = []
    for i, (s, r, values) in enumerate(
        zip(pack["samples"], ranks["queries"], scores["scores"], strict=True)
    ):
        if i != r["row"]:
            raise ValueError("Misaligned sample")
        hits = r["methods"]["fused"]["sessions"]
        records = select(s["records"], hits, s["question"], values)
        samples.append({**s, "records": records})
    return {
        **pack,
        "samples": samples,
        "shortlist": {
            "method": "minilm",
            "limit": 5,
            "original": digest(a.pack),
            "selection": digest(a.audit),
            "progress": digest(a.progress),
            "script": digest(Path(__file__)),
            "tiebreak": digest(Path(__file__).with_name("message_rank.py")),
        },
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pack", "rankings", "progress", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    result = run(args)
    if args.out.suffixes[-2:] != [".reader-pack", ".json"]:
        p.error("Output must end in .reader-pack.json")
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False)
        f.write("\n")
    print(len(result["samples"]), digest(args.out))
