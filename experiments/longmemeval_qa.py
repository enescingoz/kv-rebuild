"""Test conversation search and short answers separately on LongMemEval-S."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from tokenizers import Tokenizer

from check_seek import save_progress
from conversation_index import SessionIndex, build
from dense_reference import digest
from longmemeval import DATA_SHA, groups, required_rank
from memory_qa import ConversationReader, evaluate, respond
from native import DEFAULT_MODEL
from ranked_roles import TopicRanker
from semantic import PassageModel


def benchmark_one(search, reader, question, date, lo, hi):
    """All input beyond the question/date comes from the archive or scope."""
    start = perf_counter()
    ranks, docs = search.search(
        question, {"own": (lo, hi), "mixed": (0, len(search.index.spans))}
    )
    result = {"search_s": perf_counter() - start, "methods": {}}
    for name in ("baseline", "fused"):
        top = ranks["own"][name][:5]
        t = perf_counter()
        response, n = respond(reader, date, question, [docs[k] for k in top])
        result["methods"][name] = {
            "answer": response,
            "prompt": n,
            "generation_s": perf_counter() - t,
            "sessions": [int(k - lo) for k in top],
        }
    return result, ranks


def grade(result, ranks, i, row, lo):
    abstain = row["question_id"].endswith("_abs")
    result.update(row=i, type=row["question_type"], unanswerable=abstain)
    for name, record in result["methods"].items():
        answer = record.pop("answer")
        record.update(evaluate(answer, None if abstain else row["answer"]))
        if not abstain:
            for scope in ranks:
                record[scope] = required_rank(ranks[scope][name], row, lo)
    return result


def summarize(results):
    def counts(group):
        stats = {}
        for name in ("baseline", "fused"):
            answerable = [r["methods"][name] for r in group if not r["unanswerable"]]
            none = [r["methods"][name] for r in group if r["unanswerable"]]
            row = {
                "n": len(answerable),
                "unanswerable": len(none),
                "correct_abstentions": sum(r["abstained"] for r in none),
            }
            if answerable:
                row.update(
                    {
                        k: sum(r[k] for r in answerable)
                        for k in ("exact", "contains", "abstained")
                    }
                )
                row["mean_f1"] = mean(r["f1"] for r in answerable)
                for scope in ("own", "mixed"):
                    row[scope] = [
                        sum(r[scope] <= n for r in answerable) for n in (1, 5, 10)
                    ]
                row["exact_with_sessions"] = sum(
                    r["exact"] and r["own"] <= 5 for r in answerable
                )
            stats[name] = row
        return stats

    return {
        "k": [1, 5, 10],
        "all": counts(results),
        "by_type": {
            key: counts([r for r in results if r["type"] == key])
            for key in sorted({r["type"] for r in results})
        },
        "median_search_both_scopes_s": median(r["search_s"] for r in results),
        "median_fused_s": median(
            r["methods"]["fused"]["generation_s"] for r in results
        ),
    }


def evaluate_pool(tape, spans, users, test, rows, tok, encoder, ranker, reader):
    start = perf_counter()
    ids = tape.read(0, tape.size)
    docs = (
        (tok.decode(ids[a:b].tolist(), skip_special_tokens=False), u)
        for (a, b), u in zip(spans, users, strict=True)
    )
    blob = build(tape, spans, docs, encoder)
    index = SessionIndex(tape, blob)
    del ids, docs
    search = ConversationReader(tape, index, tok, encoder, ranker)
    info = {
        "tokens_verified": tape.size,
        "sessions": len(spans),
        "histories": len(test),
        "archive_bytes": len(tape.data),
        "index_bytes": len(blob),
        "index_s": perf_counter() - start,
        "tape_sha256": sha256(tape.data).hexdigest(),
    }
    results = []
    for i, lo, hi in test:
        row = rows[i]
        result, ranks = benchmark_one(
            search, reader, row["question"], row["question_date"], lo, hi
        )
        results.append(grade(result, ranks, i, row, lo))
        print(
            "row",
            i,
            "elapsed",
            round(perf_counter() - start, 2),
            "peak MLX",
            mx.get_peak_memory(),
            flush=True,
        )
    return info, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for name in ("data", "dense", "reranker", "reader", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--limit", type=int, help="Number of complete archives for a smoke run"
    )
    args = p.parse_args()
    if (
        args.out.exists()
        or not args.out.parent.is_dir()
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Choose a fresh report path and positive limit")
    progress = args.out.with_suffix(".progress.json")
    inputs = {
        "dataset": digest(args.data),
        "tokenizer": digest(args.model / "tokenizer.json"),
        **{
            k: digest(getattr(args, k) / "model.safetensors")
            for k in ("dense", "reranker", "reader")
        },
        **{
            k: digest(Path(__file__).with_name(k))
            for k in (
                "memory_qa.py",
                "longmemeval_qa.py",
                "longmemeval.py",
                "conversation_index.py",
                "ranked_roles.py",
                "semantic.py",
            )
        },
    }
    if inputs["dataset"] != DATA_SHA:
        p.error("Expected the pinned LongMemEval-S cleaned file")
    report = {"sha256": inputs, "mlx": mx.__version__, "queries": [], "archives": []}
    if progress.exists():
        report = json.loads(progress.read_text())
        if report["sha256"] != inputs or report["mlx"] != mx.__version__:
            p.error("Existing progress belongs to a different experiment")
    rows = json.loads(args.data.read_bytes())
    mx.set_cache_limit(48 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    encoder = PassageModel(args.dense)
    encoder.tok.enable_truncation(max_length=128)
    ranker = TopicRanker(args.reranker)
    reader = load(str(args.reader))
    for idx, (tape, spans, users, test) in enumerate(groups(rows, tok)):
        if idx == args.limit:
            break
        if idx < len(report["archives"]):
            if sha256(tape.data).hexdigest() != report["archives"][idx]["tape_sha256"]:
                raise ValueError("Pool changed since checkpoint")
            continue
        info, results = evaluate_pool(
            tape, spans, users, test, rows, tok, encoder, ranker, reader
        )
        report["archives"].append(info)
        report["queries"].extend(results)
        report["summary"] = summarize(report["queries"])
        report["peak_mlx_bytes"] = max(
            mx.get_peak_memory(), report.get("peak_mlx_bytes", 0)
        )
        report["complete"] = [r["row"] for r in report["queries"]] == list(
            range(len(rows))
        )
        save_progress(progress, report)
        print("pool", idx, report["summary"]["all"], flush=True)
    if not args.limit and not report["complete"]:
        raise RuntimeError("Incomplete evaluation")
    with args.out.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    progress.unlink()


if __name__ == "__main__":
    main()
