"""Repeat just the time questions and grade reader and tool with the same units."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

import elapsed_time
import focused_qa
from duration_score import compare
from elapsed_trial import digest, group, summary
from memory_qa import evaluate


def trial(args):
    base = json.loads(args.baseline.read_bytes())
    files = {
        p.name: digest(p)
        for p in args.reader.iterdir()
        if p.suffix in {".json", ".jinja", ".safetensors"}
    }
    hashes = base["sha256"]
    if (
        files != hashes["reader"]
        or digest(args.pack) != hashes["pack"]
        or digest(Path(focused_qa.__file__)) != hashes["prompt_script"]
        or digest(args.data) != hashes["dataset"]
    ):
        raise ValueError("Original evidence, prompt, reader and labels required")
    items = json.loads(args.pack.read_bytes())["samples"]
    chosen = [
        (i, x) for i, x in enumerate(items) if elapsed_time.UNITS.match(x["question"])
    ]
    preds = []
    mx.set_cache_limit(32 << 20)
    reader = load(str(args.reader))
    for i, x in chosen:
        pred, n = focused_qa.short_answer(
            reader, x["date"], x["question"], x["evidence"]
        )
        if n != base["queries"][i]["prompt"]:
            raise ValueError("Prompt length changed")
        tool = elapsed_time.answer(x["question"], x["date"], x["evidence"])
        preds.append((pred, tool))
        if len(preds) % 5 == 0:
            print(len(preds), flush=True)
    del reader
    mx.clear_cache()
    labels = json.loads(args.data.read_bytes())
    rows = []
    for (i, item), (text, tool) in zip(chosen, preds, strict=True):
        src = labels[i]
        old = base["queries"][i]
        absent = src["question_id"].endswith("_abs")
        if (
            item["question"] != src["question"]
            or item["date"] != src["question_date"]
            or old["row"] != i
            or old["unanswerable"] != absent
        ):
            raise ValueError("Wrong source row")
        results = evaluate(text, None if absent else src["answer"])
        if any(v != old[k] for k, v in results.items()):
            raise ValueError(f"Reader metrics changed for row {i}")
        q = item["question"]
        new = tool["text"] if tool else text
        if absent:
            before = results["abstained"]
            after = evaluate(new, None)["abstained"]
            width = 0
        else:
            score = compare(q, text, src["answer"])
            width = score["accepted_values"]
            before = score["match"]
            after = compare(q, new, src["answer"])["match"]
        rows.append(
            {
                "row": i,
                "unanswerable": absent,
                "split": group(q),
                "before": before,
                "after": after,
                "used": bool(tool),
                "accepted_values": width,
            }
        )
    return {
        "dataset": hashes["dataset"],
        "pack": hashes["pack"],
        "baseline": digest(args.baseline),
        "tool": digest(Path(elapsed_time.__file__)),
        "all": summary(rows),
        "supported_labels": sum(r["accepted_values"] > 0 for r in rows),
        **{
            key: summary([r for r in rows if r["split"] == key])
            for key in ("development", "evaluation")
        },
        "queries": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "pack", "reader", "baseline", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    result = trial(args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["all"])
