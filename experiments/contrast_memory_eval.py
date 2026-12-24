"""Evaluate lexical search on the pinned LongMemEval-S corpus, without a GPU."""

import argparse
import itertools
import json
import os
from collections import Counter, deque
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter

for key in (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from tokenizers import Tokenizer

from contrast_memory import POST, ContrastIndex, build, normalizer
from conversation_index import terms

ROOT = Path(__file__).resolve().parents[1]
DEV = frozenset({1, 4, 7, 10, 12})


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stream(path):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as f:
        if f.read(1) != "[":
            raise ValueError("Expected a JSON array")
        buf = ""
        while True:
            buf = buf.lstrip(" \r\n\t,")
            if buf.startswith("]"):
                return
            try:
                row, k = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                part = f.read(1 << 20)
                if not part:
                    raise
                buf += part
                continue
            yield row
            buf = buf[k:]


def pools(path, archives):
    rows = iter(itertools.chain(stream(path), stream(path)))
    buffer = deque()
    cursor = 0
    for group in archives:
        while sum(len(row["haystack_sessions"]) for row in buffer) < group["sessions"]:
            buffer.append(next(rows))
        yield list(buffer), cursor
        for _ in range(group["histories"]):
            buffer.popleft()
        cursor += group["histories"]


def documents(rows, group, tok):
    pos = count = 0
    limit = group["tokens_verified"]
    for row in rows:
        for date, turns in zip(
            row["haystack_dates"], row["haystack_sessions"], strict=True
        ):
            if count == group["sessions"]:
                if tok and pos != limit:
                    raise ValueError("Archive length mismatch")
                return
            text = (
                date + "\n" + "".join(f"{m['role']}: {m['content']}\n" for m in turns)
            )
            parts = [(m["role"] == "user", m["content"]) for m in turns]
            if tok:
                ids = tok.encode(text, add_special_tokens=False).ids
                if pos + len(ids) > limit:
                    if count + 1 != group["sessions"]:
                        raise ValueError("Premature clip")
                    ids = ids[: limit - pos]
                    text = tok.decode(ids, skip_special_tokens=False)
                    parts = [(False, text)]
                pos += len(ids)
            yield text, parts
            count += 1


def scored(rows, group, cursor):
    first = 0
    for i, row in enumerate(rows[: group["histories"]], cursor):
        hi = first + len(row["haystack_sessions"])
        if not row["question_id"].endswith("_abs"):
            yield i, row, first, hi
        first = hi


def needed_rank(order, row, first):
    needed = set(row["answer_session_ids"])
    sessions = row["haystack_session_ids"]
    for rank, index in enumerate(order, 1):
        j = int(index) - first
        if 0 <= j < len(sessions):
            needed.discard(sessions[j])
        if not needed:
            return rank
    raise ValueError("Missing gold label")


class Baseline:
    """Recompute full-text BM25 to verify exact pool and score equivalence."""

    def __init__(self, docs):
        entries = (
            (term, i, tf)
            for i, (text, _) in enumerate(docs)
            for term, tf in Counter(terms(text)).items()
        )
        post = np.fromiter(entries, dtype=POST)
        self.post = post[np.argsort(post["term"], kind="stable")]
        self.keys = self.post["term"].astype(np.int64)
        self.lengths = np.bincount(
            self.post["turn"], weights=self.post["tf"], minlength=len(docs)
        )

    def rank(self, question, lo, hi):
        norm = normalizer(self.lengths[lo:hi])
        scores = np.zeros(hi - lo)
        for term in dict.fromkeys(terms(question)):
            a, b = np.searchsorted(self.keys, [term, term + 1])
            p = self.post[a:b]
            p = p[(p["turn"] >= lo) & (p["turn"] < hi)]
            ix = p["turn"] - lo
            tf = p["tf"].astype(float)
            idf = np.log((hi - lo + 1) / (len(ix) + 0.5))
            scores[ix] += idf * 2.2 * tf / (tf + norm[ix])
        return lo + np.argsort(-scores, kind="stable")


def evaluate(rows, group, cursor, tok, refs, reranked):
    docs = list(documents(rows, group, tok))
    if len(docs) != group["sessions"]:
        raise ValueError("Incomplete pool")
    original = Baseline(docs)
    start = perf_counter()
    blob = build(parts for _, parts in docs)
    index = ContrastIndex(blob)
    result = {
        "sessions": len(docs),
        "index_bytes": len(blob),
        "archive_bytes": group["archive_bytes"],
        "build_s": round(perf_counter() - start, 4),
    }
    rankings = []
    for i, row, lo, hi in scored(rows, group, cursor):
        q = row["question"]
        for scope, pool, a, b in [
            ("own", "original", lo, hi),
            ("mixed", "pooled", 0, len(docs)),
        ]:
            baseline = original.rank(q, a, b)
            start = perf_counter()
            ranks = index.rank(q, a, b)
            secs = perf_counter() - start
            measured = {k: needed_rank(order, row, lo) for k, order in ranks.items()}
            base = refs[i][pool]
            if needed_rank(baseline, row, lo) != base["bm25"]:
                raise ValueError(f"Baseline mismatch on row {i} in {scope}")
            measured.update(base, reranked=reranked[i]["methods"]["fused"][scope])
            rankings.append((scope, row["question_type"], measured, secs))
    return result, rankings


def summarize(rows):
    summary = {}
    for scope in ("own", "mixed"):
        group = [x for x in rows if x[0] == scope]
        values = [r for _, _, r, _ in group]
        summary[scope] = {
            "n": len(group),
            "complete": {
                method: [sum(r[method] <= k for r in values) for k in (1, 5, 10)]
                for method in values[0]
            },
            "top5_pairs": {
                base: {
                    "gained": sum(r["speaker"] <= 5 < r[base] for r in values),
                    "lost": sum(r[base] <= 5 < r["speaker"] for r in values),
                }
                for base in ("bm25", "hybrid", "reranked")
            },
            "rank_median_ms": round(1000 * median(t for _, _, _, t in group), 3),
        }
    return summary


def run(args):
    old = ROOT / "runs/dev/longmemeval.json"
    second = ROOT / "runs/overnight/public-qa.json"
    ref = json.loads(old.read_bytes())
    other = json.loads(second.read_bytes())
    if (
        digest(args.data) != ref["data_sha256"]
        or digest(args.tokenizer) != ref["tokenizer_sha256"]
    ):
        raise ValueError("Expected pinned LongMemEval-S and Qwen tokenizer")
    tok = Tokenizer.from_file(str(args.tokenizer))
    refs = {r["row"]: r for r in ref["queries"]}
    reports = []
    folds = {"development": [], "held_out": []}
    for i, (rows, cursor) in enumerate(pools(args.data, ref["archives"])):
        group = ref["archives"][i]
        report, scores = evaluate(rows, group, cursor, tok, refs, other["queries"])
        report["fold"] = "development" if i in DEV else "held_out"
        folds[report["fold"]].extend(scores)
        reports.append(report)
        print("verified pool", i, "index bytes", report["index_bytes"], flush=True)
    all_rows = folds["development"] + folds["held_out"]
    if len(all_rows) != 2 * len(refs) or len(refs) != 470:
        raise ValueError("Incomplete retrieval comparison")
    return {
        "input_sha256": {
            "dataset": ref["data_sha256"],
            "tokenizer": ref["tokenizer_sha256"],
            "baseline": digest(old),
            "reranked": digest(second),
        },
        "code_sha256": {
            p: digest(Path(__file__).with_name(p))
            for p in (
                "contrast_memory_eval.py",
                "contrast_memory.py",
                "conversation_index.py",
            )
        },
        "archives": reports,
        "k": [1, 5, 10],
        "verified_bm25_ranks": len(all_rows),
        "all": summarize(all_rows),
        **{k: summarize(v) for k, v in folds.items()},
        "top5_by_type": {
            kind: {
                scope: {
                    "n": sum(s == scope and t == kind for s, t, _, _ in all_rows),
                    **{
                        m: sum(
                            r[m] <= 5
                            for s, t, r, _ in all_rows
                            if s == scope and t == kind
                        )
                        for m in ("bm25", "speaker", "hybrid", "reranked")
                    },
                }
                for scope in ("own", "mixed")
            }
            for kind in sorted({kind for _, kind, _, _ in all_rows})
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path.home() / "models/Qwen2.5-1.5B/tokenizer.json",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        p.error("Choose an unused file in an existing directory")
    result = run(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["all"], indent=2))
