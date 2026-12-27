"""Export and verify the chain from the direct reference to later boundaries."""

import argparse
import json
from pathlib import Path

from .audit import require, valid_hash
from .history import CHUNK, LAYERS, read_report, report_path, save_json, sha


def fingerprint(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def export(root, chain):
    """Keep each recomputed tensor digest and bind it to the original build."""
    report = {k: v for k, v in chain.items() if k != "extensions"}
    report["extensions"] = []
    for observed in chain["extensions"]:
        end = observed["end"]
        source = read_report(root, end)
        require(
            sha(report_path(root, end).read_bytes()) == observed["checkpoint_sha256"],
            "Wrong build report",
        )
        report["extensions"].append(
            {
                **observed,
                "previous_checkpoint": source["previous"],
                "build_states_sha256": fingerprint(
                    [row["state"] for row in source["layers"]]
                ),
                "build_hidden_sha256": fingerprint(source["hidden"]),
            }
        )
    return report


def verify(report, direct_bytes, initial, endpoint=None):
    direct = json.loads(direct_bytes)
    require(
        sha(direct_bytes) == report["direct_sha256"] and direct["mode"] == "direct",
        "Wrong direct report",
    )
    for k in ("model", "revision"):
        require(report[k] == initial[k] == direct[k], "Different checkpoint revision")
    require(
        initial["state"] == direct["state"]
        and initial["hidden"] == direct["hidden"]
        and initial["prefix_sha256"] == direct["prefix_sha256"],
        "Wrong direct anchor",
    )
    n = report["anchor"]
    require(n == initial["prefix"] == direct["prefix"] and n > 0, "Wrong anchor length")
    previous = report["initial_checkpoint"]
    require(
        previous == initial["checkpoint_sha256"] and valid_hash(previous),
        "Wrong anchor checkpoint",
    )
    lengths = []
    for stage in report["extensions"]:
        end = stage["end"]
        require(
            stage["start"] == n and end > n and n % CHUNK == 0,
            "Nonconsecutive segments",
        )
        require(
            stage["previous_checkpoint"] == previous
            and valid_hash(stage["checkpoint_sha256"]),
            "Broken checkpoint link",
        )
        require(valid_hash(stage["prefix_sha256"]), "Missing input digest")
        require(
            0 < stage["tile"] <= CHUNK and not stage["tile"] % 4,
            "Invalid reference tile",
        )
        require(
            stage["elapsed"] > 0 and stage["peak_process_bytes"] > 0,
            "Missing reference measurements",
        )
        require(
            set(stage["hidden"])
            == {str(min(x + CHUNK, end)) for x in range(n, end, CHUNK)},
            "Missing recomputed hidden rows",
        )
        require(
            all(map(valid_hash, stage["hidden"].values())), "Malformed hidden digest"
        )
        require(len(stage["state"]) == 40, "Missing decoder layer")
        for i, parts in enumerate(stage["state"]):
            if i in LAYERS:
                require(len(parts) == 6 and parts[-1] == 4, "Bad QSA cache")
                parts = parts[:-1]
            else:
                require(len(parts) == (4 if i == 1 else 2), "Bad recurrent cache")
            require(all(map(valid_hash, parts)), "Malformed cache digest")
        require(
            fingerprint(stage["state"]) == stage["build_states_sha256"],
            "Cache differs from build",
        )
        require(
            fingerprint(stage["hidden"]) == stage["build_hidden_sha256"],
            "Hidden rows differ from build",
        )
        n = end
        previous = stage["checkpoint_sha256"]
        lengths.append(n)
    require(lengths, "No recomputed suffix")
    if endpoint is not None:
        require(
            endpoint["prefix"] == n
            and endpoint["prefix_sha256"] == report["extensions"][-1]["prefix_sha256"]
            and previous == endpoint["checkpoint_sha256"],
            "Unrelated endpoint",
        )
    return lengths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--direct", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--query", type=Path, required=True)
    args = p.parse_args()
    if bool(args.source) != bool(args.root):
        p.error(
            "Export needs both the local checkpoint directory and the recomputed chain"
        )
    report = (
        export(args.root, json.loads(args.source.read_bytes()))
        if args.source
        else json.loads(args.certificate.read_bytes())
    )
    targets = verify(
        report,
        args.direct.read_bytes(),
        json.loads(args.initial.read_bytes()),
        json.loads(args.query.read_bytes()),
    )
    if args.source:
        save_json(args.certificate, report)
    print(
        f"Matched {len(targets)} extensions from {report['anchor']:,} through {targets[-1]:,} tokens"
    )


if __name__ == "__main__":
    main()
