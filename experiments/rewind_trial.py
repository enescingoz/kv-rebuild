"""Find a semantic cue, rewind to its last token, and compare with sequential Qwen.

No reference, expected answer or gold position is passed to the inference path.
A separate known-offset check after scoring isolates errors in search and replay.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from alias_replication import make_aliases
from check_seek import N, step
from cone import PAGE
from dense_reference import digest
from event_memory import EventMemory, build_events
from native import DEFAULT_MODEL, SINK, State, load_model
from pages import TAIL
from ranked_roles import RankedRoles, TopicRanker
from rewind import Cursor, Engine, Roles, answer, rewind
from rewind_reference import identity
from semantic import PassageModel
from stream_ranker import StreamRanker


def prepare_engine(model, tok, tape, encoder, ranker):
    blob = build_events(tok, tape, encoder)
    reader = EventMemory(tok, tape, blob, encoder)
    return Engine(model, tape, Roles(RankedRoles(reader, ranker.bidirectional))), len(
        blob
    )


def compact(cursor, span):
    """Keep sinks and the requested sentence. This is an approximate QA context."""
    a, b = span
    if b != cursor.end or a < SINK or b - a > min(TAIL + 1, cursor.cache.size - SINK):
        raise ValueError("Sentence does not fit in the visible cache")
    begin = cursor.cache.size - (b - a)
    state = cursor.cache.gather(np.r_[:SINK, begin : cursor.cache.size])
    mx.eval(state.kv)
    return state


def reread(model, tape, span):
    a, b = span
    ids = np.concatenate([tape.read(0, SINK), tape.read(a, b)])
    h, cache = step(model, State(), ids)
    return Cursor(h[:, -1:, :], cache, len(ids))


def predict_case(engine, tok, question, steps, reverse):
    start = perf_counter()
    candidates = engine.find(question)
    row = {"found": list(candidates), "search_s": perf_counter() - start}
    if len(candidates) != 1:
        return row
    span = candidates[0]
    for method in ("read", "resume") if reverse else ("resume", "read"):
        start = perf_counter()
        if method == "resume":
            point = rewind(engine.model, engine.tape, span[1])
        else:
            point = reread(engine.model, engine.tape, span)
        loaded = perf_counter()
        sig = point.signature(engine.model, steps)
        decoded = perf_counter()
        state = compact(point, span) if method == "resume" else point.cache
        reply = answer(engine.model, tok, state, question)
        row[method] = {
            "prepare_s": loaded - start,
            "continue_s": decoded - loaded,
            "answer_s": perf_counter() - decoded,
            "signature": sig,
            "reply": reply,
        }
    return row


def compare(row, case, ref):
    span = tuple(ref["span"])
    if (span,) != case.evidence:
        raise ValueError("Reference question order or positions differ")
    row["correct_span"] = row["found"] == [span]
    row["target"] = span
    for name in ("resume", "read"):
        if name not in row:
            continue
        pred = row[name]
        actual = pred["signature"]
        goal = ref["reference"]
        pred["matching_tokens"] = sum(
            i == j for i, j in zip(actual["tokens"], goal["tokens"], strict=True)
        )
        pred["matching_logits"] = actual["logits_sha256"] == goal["logits_sha256"]
        pred["matching_state"] = all(
            actual[k] == goal[k] for k in ("kv_sha256", "hidden_sha256")
        )
        pred["exact"] = actual == goal
        pred["answer_correct"] = (
            pred["reply"]["name"].casefold() == case.answer.casefold()
        )


def summary(rows):
    hits = [r for r in rows if r["correct_span"]]
    results = {
        "queries": len(rows),
        "correct_span": len(hits),
        "no_unique_span": sum(len(r["found"]) != 1 for r in rows),
        "known_offset_exact": sum(r["known_offset_exact"] for r in rows),
        "median_search_s": median(r["search_s"] for r in rows),
    }
    for name in ("resume", "read"):
        answered = [r for r in rows if name in r]
        result = {
            k: sum(r[name][k] for r in hits)
            for k in (
                "matching_tokens",
                "matching_logits",
                "matching_state",
                "exact",
                "answer_correct",
            )
        }
        result["total_answers_correct"] = sum(
            r[name]["answer_correct"] for r in answered
        )
        if answered:
            for part in ("continue_s", "answer_s"):
                latency = [
                    r["search_s"] + r[name]["prepare_s"] + r[name][part]
                    for r in answered
                ]
                result["median_to_" + part] = median(latency)
                result["p95_to_" + part] = float(np.percentile(latency, 95))
            result["median_ready_s"] = median(
                r["search_s"] + r[name]["prepare_s"] for r in answered
            )
        results[name] = result
    return results


def run(args):
    mx.set_cache_limit(48 << 20)
    ranker = StreamRanker(args.reranker) if args.stream_ranker else None
    model, tok = load_model(args.model)
    tape, cases = make_aliases(tok, args.tokens)
    info = identity(args.model, tape, args.steps)
    encoder = PassageModel(args.dense)
    if ranker is None:
        ranker = TopicRanker(args.reranker)
    t = perf_counter()
    engine, index_size = prepare_engine(model, tok, tape, encoder, ranker)
    index_time = perf_counter() - t
    rows = []
    for i, case in enumerate(cases):
        rows.append(predict_case(engine, tok, case.question, args.steps, i % 2))
        print("question", i + 1, "peak MLX", mx.get_peak_memory(), flush=True)

    # Grading and fallback diagnostics start only after all blind predictions.
    reference = json.loads(args.reference.read_bytes())
    if info != reference["identity"] or info["tokens"] != reference["processed"]:
        raise ValueError("Model, input, steps or MLX version mismatch")
    for row, case, ref in zip(rows, cases, reference["rows"], strict=True):
        compare(row, case, ref)
        if row["correct_span"]:
            row["known_offset_exact"] = row["resume"]["exact"]
        else:
            cursor = rewind(model, tape, row["target"][1])
            row["oracle_signature"] = cursor.signature(model, args.steps)
            row["known_offset_exact"] = row["oracle_signature"] == ref["reference"]
    return {
        "identity": info,
        "reference_sha256": digest(args.reference),
        "index_bytes": index_size,
        "index_s": index_time,
        "encoder_sha256": digest(args.dense / "model.safetensors"),
        "ranker_sha256": digest(args.reranker / "model.safetensors"),
        "summary": summary(rows),
        "rows": rows,
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--reranker", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument(
        "--stream-ranker",
        action="store_true",
        help="Keep only the first eight ranker layers resident",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not PAGE <= a.tokens <= N or a.tokens % PAGE or not 1 <= a.steps <= 64:
        p.error("Use 1 to 64 pages and 1 to 64 predictions")
    if not a.reference.is_file() or a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose an existing reference and an unused output file")
    result = run(a)
    if a.stream_ranker:
        result["resident_ranker_layers"] = 8
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
