"""Verify committed segments and compare candidate outputs to reference runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import LIMIT, MAX_PREFIX, STOP
from .history import (
    CHUNK,
    LAYERS,
    SIZES,
    check_span,
    read_report,
    read_tokens,
    report_path,
    save_json,
    sha,
    state_path,
)
from .rounds import verify_rounds


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def valid_hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def check_chain(root, n):
    end = n
    latest = read_report(root, n)
    ids = read_tokens(root, latest["tokens"])
    document = latest["tokens"].get("document")
    if document is not None:
        require(
            document["positions"] == n and document["tape_sha256"] == sha(ids),
            "Incomplete document",
        )
    require(len(ids) == n, "Wrong archive length")
    hidden = {}
    segments = 0
    state_bytes = 0
    elapsed = 0
    peak = 0
    while end:
        manifest = read_report(root, end)
        start = manifest["start"]
        require(
            manifest["revision"] == latest["revision"]
            and manifest["model"] == latest["model"],
            "Mixed checkpoint revisions",
        )
        require(
            not start % CHUNK
            and (
                not end % CHUNK
                or end == MAX_PREFIX
                or (document is not None and end == n and end % 4 == 0)
            )
            and manifest["tokens"].get("document") == document,
            "Bad checkpoint boundary",
        )
        require(
            sha(ids[:end]) == manifest["tokens"]["sha256"]
            and end == manifest["tokens"]["count"],
            "Prefix content changed",
        )
        if start:
            require(
                sha(report_path(root, start).read_bytes()) == manifest["previous"],
                "Broken checkpoint chain",
            )
        else:
            require(manifest["previous"] is None, "Unanchored first checkpoint")
        path = state_path(root, end)
        require(
            sha(path.read_bytes()) == manifest["state_sha256"]
            and path.stat().st_size == manifest["state_bytes"],
            "State snapshot corrupted",
        )
        state_bytes += manifest["state_bytes"]
        rows = manifest["hidden"]
        require(
            set(rows) == {str(min(end, a + CHUNK)) for a in range(start, end, CHUNK)}
            and all(map(valid_hash, rows.values())),
            "Incomplete hidden rows",
        )
        hidden.update(rows)
        require(
            [row["i"] for row in manifest["layers"]] == list(range(40)),
            "Incomplete layer list",
        )
        for i in LAYERS:
            spans = manifest["layers"][i]["segments"]
            require(set(spans) == set(SIZES), "Missing layer payload")
            for kind, expected in spans.items():
                check_span(root, i, kind, start, end, expected)
        elapsed += manifest["elapsed"]
        peak = max(peak, manifest["peak_process_bytes"])
        segments += 1
        end = start
    return {
        "prefix": n,
        "prefix_sha256": sha(ids),
        "segments": segments,
        "hidden": hidden,
        "kv_bytes": n * len(LAYERS) * SIZES["kv"],
        "index_bytes": n * len(LAYERS) * SIZES["index"],
        "pool_bytes": n * len(LAYERS) * SIZES["pool"],
        "recurrent_bytes": latest["state_bytes"],
        "all_recurrent_bytes": state_bytes,
        "tape_bytes": latest["tokens"]["bytes"],
        "build_seconds": elapsed,
        "build_peak_bytes": peak,
        "checkpoint_sha256": sha(report_path(root, n).read_bytes()),
    }


def compare_direct(root, chain, reference):
    manifest = read_report(root, chain["prefix"])
    return compare_states(prefix_evidence(manifest, chain), reference)


def prefix_evidence(manifest, chain):
    """State and hidden digests for an offline comparison without model access."""
    return {
        "model": manifest["model"],
        "revision": manifest["revision"],
        "prefix": chain["prefix"],
        "prefix_sha256": chain["prefix_sha256"],
        "checkpoint_sha256": chain["checkpoint_sha256"],
        "hidden": chain["hidden"],
        "state": [item["state"] for item in manifest["layers"]],
    }


def compare_states(chain, reference):
    require(
        reference["mode"] == "direct" and chain["prefix"] == reference["prefix"],
        "Wrong direct control",
    )
    require(chain["prefix_sha256"] == reference["prefix_sha256"], "Different input IDs")
    require(chain["hidden"] == reference["hidden"], "Different final hidden rows")
    require(
        (chain["model"], chain["revision"])
        == (reference["model"], reference["revision"]),
        "Different weights",
    )
    states = chain["state"]
    require(len(states) == 40 and states == reference["state"], "Different cache state")
    for layer, parts in enumerate(states):
        if layer in LAYERS:
            require(len(parts) == 6 and parts[-1] == 4, "Missing QSA state")
            parts = parts[:-1]
        else:
            require(len(parts) == (4 if layer == 1 else 2), "Missing recurrent state")
        require(all(map(valid_hash, parts)), "Invalid state digest")
    return {
        "layers": len(states),
        "tensors": sum(isinstance(x, str) for row in states for x in row),
        "hidden_values": chain["prefix"] * 8192,
        "token_ids": chain["prefix"],
    }


def compare_predictions(candidate, reference):
    for field in ["prefix", "prefix_sha256", "revision", "model"]:
        require(candidate[field] == reference[field], f"Different {field}")
    require(
        4096 <= candidate["prefix"] <= MAX_PREFIX
        and valid_hash(candidate["prefix_sha256"]),
        "Invalid prefix",
    )
    direct = reference["mode"] == "direct"
    require(direct or reference["mode"] == "continuation", "Unknown control")
    if not direct:
        require(
            candidate["checkpoint_sha256"] == reference["checkpoint_sha256"]
            and valid_hash(candidate["checkpoint_sha256"]),
            "Different snapshot",
        )
        pooled = reference["pooled_sha256"]
        require(
            set(pooled) == set(map(str, LAYERS))
            and all(map(valid_hash, pooled.values())),
            "Incomplete index control",
        )
    expected = reference["results"]
    actual = candidate["results"]
    require(
        expected
        and (
            len(expected) == len(actual) or (direct and len(expected) == 1 and actual)
        ),
        "Wrong prompt count",
    )
    session = candidate.get("session", False)
    require(
        session is reference.get("session", False) and (not session or not direct),
        "Mismatched session mode",
    )
    paired = candidate.get("mtp", False)
    require(isinstance(paired, bool) and (not paired or session), "Invalid MTP session")
    joint = candidate.get("joint_kv", False)
    require(type(joint) is bool and (not joint or paired), "Invalid KV union mode")
    start = candidate["prefix"]
    predictions = 0
    visible = 0
    for r, c in zip(expected, actual[: len(expected)], strict=True):
        require(("rounds" in c) == paired, "Missing or unexpected MTP accounting")
        require(r["prompt"] == c["prompt"], "Different question")
        require(
            0 < len(c["steps"]) == len(r["steps"]) <= candidate["limit"],
            "Truncated transcript",
        )
        offset = c["steps"][0]["offset"]
        require(offset > start, "Question missing")
        if session:
            require(c["start"] == r["start"] == start, "Discontinuous conversation")
            require(
                c["input_count"] == r["input_count"] == offset - start,
                "Wrong turn length",
            )
            require(
                valid_hash(c["input_sha256"])
                and c["input_sha256"] == r["input_sha256"],
                "Conversation input changed",
            )
            require(c["answer"] == r["answer"], "Visible response changed")
        for j, (a, b) in enumerate(zip(c["steps"], r["steps"], strict=True)):
            require(
                a["offset"] == offset + j and a["offset"] <= LIMIT, "Wrong position"
            )
            require(
                isinstance(a["token"], int)
                and isinstance(a["stop"], bool)
                and a["stop"] == (a["token"] in STOP)
                and 0 <= a["token"] < 248320,
                "Bad token",
            )
            require(not a["stop"] or j == len(r["steps"]) - 1, "Generated after stop")
            for field in ("token", "offset", "stop", "logits_sha256", "hidden_sha256"):
                require(a[field] == b[field], f"Mismatch in {field} on prediction {j}")
            require(
                valid_hash(a["logits_sha256"]) and valid_hash(a["hidden_sha256"]),
                "Missing digests",
            )
            require(
                0
                < a["kv_bytes"]
                <= 10 * 512 * 8192 * (offset - start if j == 0 else 1),
                "Invalid logical KV count",
            )
            require(a["expert_bytes"] > 0, "No expert traffic recorded")
            if candidate.get("expert_slots", 0) and (not paired or not j):
                require(
                    0 <= a["expert_file_bytes"] <= a["expert_bytes"],
                    "Invalid expert traffic",
                )
                require(a["expert_file_bytes"] % 1769472 == 0, "Partial expert fetch")
                if j:
                    require(
                        a["expert_bytes"] == 40 * 8 * 1769472, "Missing expert input"
                    )
            predictions += 1
            visible += int(not a["stop"])
        if paired:
            verify_rounds(c, candidate["limit"], candidate["expert_slots"], joint=joint)
        if session:
            start = c["steps"][-1]["offset"]
        require(
            c["steps"][-1]["stop"] or len(c["steps"]) == candidate["limit"],
            "Stopped early",
        )
        require(
            c["visible_tokens"] == len(c["steps"]) - int(c["steps"][-1]["stop"]),
            "Visible count mismatch",
        )
    return {
        "prompts": len(expected),
        "predictions": predictions,
        "visible_tokens": visible,
        "logits": predictions * 248320,
        "hidden_values": predictions * 8192,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--query", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--direct", type=Path)
    p.add_argument("--prefix-evidence", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    candidate = json.loads(args.query.read_bytes())
    ref = json.loads(args.reference.read_bytes())
    results = {"continuation": compare_predictions(candidate, ref)}
    if args.root:
        chain = check_chain(args.root, candidate["prefix"])
        require(
            chain["checkpoint_sha256"] == candidate["checkpoint_sha256"]
            and chain["prefix_sha256"] == candidate["prefix_sha256"],
            "Wrong saved prefix",
        )
        if args.direct:
            direct = json.loads(args.direct.read_bytes())
            results["direct_prefix"] = compare_direct(args.root, chain, direct)
            results["direct_question"] = compare_predictions(candidate, direct)
        if args.prefix_evidence:
            save_json(
                args.prefix_evidence,
                prefix_evidence(read_report(args.root, chain["prefix"]), chain),
            )
        del chain["hidden"]
        results["archive"] = chain
    elif args.direct:
        if not args.prefix_evidence:
            p.error("Without --root direct checks require saved --prefix-evidence")
        evidence = json.loads(args.prefix_evidence.read_bytes())
        require(
            evidence["checkpoint_sha256"] == candidate["checkpoint_sha256"],
            "Wrong prefix evidence",
        )
        direct = json.loads(args.direct.read_bytes())
        results["direct_prefix"] = compare_states(evidence, direct)
        results["direct_question"] = compare_predictions(candidate, direct)

    if args.output:
        save_json(args.output, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
