"""Find a session and restore local inference in one process, without saved ranks.

Pack the first complete LongMemEval-S pool separately to keep dataset loading
out of the query peak. The replay process loads Qwen, search models and index.
Only after the last prediction do we open the saved comparison reports.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from cone import Tape
from conversation_index import SessionIndex, build
from conversation_rewind import branch
from dense_reference import digest
from experiment import encode
from longmemeval import DATA_SHA, groups
from memory_qa import ConversationReader
from native import DEFAULT_MODEL, load_model
from rewind import resume_conversation
from semantic import PassageModel
from stream_ranker import StreamRanker


def encoder(path):
    net = PassageModel(path)
    net.tok.enable_truncation(max_length=128)
    return net


def pack(a):
    if digest(a.data) != DATA_SHA:
        raise ValueError("Dataset mismatch")
    rows = json.loads(a.data.read_bytes())
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, spans, turns, queries = next(groups(rows, tok))
    ids = tape.read(0, tape.size)
    docs = (
        (tok.decode(ids[x:y].tolist(), skip_special_tokens=False), u)
        for (x, y), u in zip(spans, turns, strict=True)
    )
    index = build(tape, spans, docs, encoder(a.dense))
    requests = [(lo, hi, rows[i]["question"]) for i, lo, hi in queries]
    if [i for i, _, _ in queries] != list(range(len(requests))):
        raise ValueError("Unexpected first pool")
    a.directory.mkdir(mode=0o700)
    (a.directory / "tape.qbc").write_bytes(tape.data)
    (a.directory / "sessions.idx").write_bytes(index)
    (a.directory / "requests.json").write_text(json.dumps(requests))
    print(len(requests), len(tape.data), len(index))


def trial(a):
    tape = Tape((a.directory / "tape.qbc").read_bytes())
    blob = (a.directory / "sessions.idx").read_bytes()
    index = SessionIndex(tape, blob)
    requests = json.loads((a.directory / "requests.json").read_bytes())
    ranker = StreamRanker(a.reranker, resident=0)
    model, tok = load_model(a.model)
    search = ConversationReader(tape, index, tok, encoder(a.dense), ranker)
    rows = []
    for i, (lo, hi, question) in enumerate(requests):
        t = perf_counter()
        hit = resume_conversation(model, search, question, lo, hi)
        prompt = encode(tok, "user: " + question + "\nassistant:")
        candidate = branch(model, hit.cursor, prompt, 4)
        total = perf_counter() - t
        rows.append(
            {
                "row": i,
                "session": hit.session,
                "end": hit.cursor.end,
                "history_tokens": index.span(hi - 1)[1] - index.span(lo)[0],
                "search_s": hit.search_s,
                "rewind_s": hit.rewind_s,
                "through_predictions_s": total - hit.search_s,
                "total_s": total,
                "candidate": candidate,
            }
        )
        if i % 5 == 0:
            print(
                i + 1, round(rows[-1]["total_s"], 2), mx.get_peak_memory(), flush=True
            )
    ref = json.loads(a.reference.read_bytes())
    ranking = json.loads(a.rankings.read_bytes())
    expected = ranking["archives"][0]
    if (
        len(rows) != expected["histories"]
        or sha256(tape.data).hexdigest() != expected["tape_sha256"]
        or ref["identity"]["rankings_sha256"] != digest(a.rankings)
        or digest(a.model / "model.safetensors") != ref["identity"]["weights_sha256"]
        or digest(a.model / "tokenizer.json") != ranking["sha256"]["tokenizer"]
        or any(
            digest(getattr(a, k) / "model.safetensors") != ranking["sha256"][k]
            for k in ("dense", "reranker")
        )
    ):
        raise ValueError("Wrong reference inputs")
    for row in rows:
        i = row["row"]
        q = ranking["queries"][i]
        target = ref["rows"][i]
        row["same_session"] = row["session"] == q["methods"]["fused"]["sessions"][0]
        row["same_branch"] = row["candidate"] == target["candidate"]
        row["answerable"] = not q["unanswerable"]
        row["all_evidence_in_top_one"] = (
            row["answerable"]
            and row["same_session"]
            and q["methods"]["fused"]["own"] == 1
        )
    return {
        "reference_sha256": digest(a.reference),
        "tokens": tape.size,
        "archive_bytes": len(tape.data),
        "index_bytes": len(blob),
        "rows": rows,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "summary": {
            **{
                k: sum(r[k] for r in rows)
                for k in (
                    "same_session",
                    "same_branch",
                    "answerable",
                    "all_evidence_in_top_one",
                )
            },
            "median_search_s": median(r["search_s"] for r in rows),
            "median_ready_s": median(r["search_s"] + r["rewind_s"] for r in rows),
            "median_total_s": median(r["total_s"] for r in rows),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, keys in (
        ("pack", ("data",)),
        ("query", ("rankings", "reference", "reranker", "out")),
    ):
        cmd = sub.add_parser(action)
        cmd.add_argument("--model", type=Path, default=DEFAULT_MODEL)
        for key in ("directory", "dense", *keys):
            cmd.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    mx.set_cache_limit(16 << 20)
    if args.action == "pack":
        pack(args)
    else:
        if args.out.exists() or not args.out.parent.is_dir():
            p.error("Use a fresh output path")
        result = trial(args)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result["summary"])
