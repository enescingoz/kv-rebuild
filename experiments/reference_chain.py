"""Verify the ancestry of streamed reference reports back to a pinned stock run."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

from dense_reference import BLOCK, CONTEXT, QUESTIONS, digest, identity, prepare
from full_reference import branch_inputs, settings, verify_choices
from history_readback import prefix, stage
from native import DEFAULT_MODEL, LAYERS
from staged_dense import HIDDEN


def snapshot(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def pairs(seg):
    return [r["kv_sha256"] for r in seg["layers"]]


def lineage(build):
    return {s["end"]: (pairs(s), s["last"]) for s in build["segments"]}


def check_link(
    ref, build, probe, info, config, tok, parent, prior, anchor, build_sha, probe_sha
):
    n = info["tokens"]
    signatures = lineage(build)
    code = {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in ("streamed_reference", "full_reference", "reference_checkpoint")
    }
    if (
        not 0 <= parent < n
        or n % BLOCK
        or ref["method"] != "stock_layer_audit"
        or ref["passed"] is not True
        or ref["row_storage"] != "disk"
        or ref["implementation"] != code
        or ref["identity"] != info
        or build["identity"] != info
        or probe["identity"] != info
        or build["tokens_verified"] != n
        or ref["context"] != config
        or ref["anchor_sha256"] != anchor
        or ref["anchor_tokens"] != parent
        or bool(anchor) != bool(parent)
        or ref["independently_computed_rows"] != n - parent
        or ref["build_sha256"] != build_sha
        or probe["build_sha256"] != build_sha
        or ref["probe_sha256"] != probe_sha
        or not probe["after_all_tokens"]
        or probe["method"] != "split"
        or list(signatures) != [s["end"] for s in build["segments"]]
        or list(signatures) != [*range(build["segment"], n, build["segment"]), n]
        or any(signatures.get(k) != v for k, v in prior.items())
        or len(ref["layer_sha256"]) != LAYERS
        or any(len(x) != 2 for x in ref["layer_sha256"])
        or signatures[n] != (ref["layer_sha256"], ref["last"])
        or probe["suffix"]["scores"] != [ref["last"]]
        or probe["suffix"]["prefix"] != n - BLOCK
    ):
        raise ValueError("Broken reference chain")
    prompts = branch_inputs(tok, probe["branches"], n, True)
    width = [sum(map(len, x)) for x in prompts]
    count = verify_choices(ref["branches"], probe["branches"])
    if (
        ref["extrapolated"] != (n + max(width) > CONTEXT)
        or ref["predictions"] != count
        or count != len(QUESTIONS) * 4
        or ref["bytes_per_checkpoint"] != (n - parent + sum(width)) * HIDDEN * 2
    ):
        raise ValueError("Wrong scores or context")
    return signatures


def compare_rows(tail, whole, fresh_rows):
    """The reference writes pre-normalization history rows then all private rows."""
    if (
        fresh_rows.stat().st_size != whole["bytes_per_checkpoint"]
        or digest(fresh_rows) != whole["hidden_file_sha256"]
    ):
        raise ValueError("Wrong full-width hidden rows")
    with fresh_rows.open("rb") as f:
        f.seek(tail["anchor_tokens"] * HIDDEN * 2)
        h = sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
    if h.hexdigest() != tail["hidden_file_sha256"]:
        raise ValueError("Chained hidden rows differ")
    return tail["bytes_per_checkpoint"] // 2


def verify(a):
    root, anchor = snapshot(a.root)
    if anchor != a.root_sha256:
        raise ValueError("Unexpected root digest")
    chain = [tuple(map(snapshot, paths)) for paths in a.link]
    last = chain[-1][0][0]["identity"]["tokens"]
    count = last + (BLOCK if a.stock else 0)
    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    tape, ids = prepare(tok, count, a.ids)
    info = identity(a.model, tape, ids)
    config = settings(a.model)
    parent = root["identity"]["tokens"]
    if root["identity"] != prefix(info, ids, parent):
        raise ValueError("Different model, runtime or prefix")
    if a.native:
        current, hashes = stage(a.root, info, ids, a.native)
        native, stock_hash = snapshot(a.native)
        if (
            current != root
            or root["reference_sha256"] != stock_hash
            or native["method"] != "stock_mlx_lm"
            or native["identity"] != prefix(info, ids, CONTEXT)
        ):
            raise ValueError("Staged root uses a different native control")
        end = root["suffix_blocks"][str(parent)]
    else:
        if (
            root["method"] != "stock_mlx_lm"
            or parent > CONTEXT
            or len(root["blocks"]) != parent // BLOCK
        ):
            raise ValueError("Expected a stock root")
        hashes, end = root["layer_sha256"], root["blocks"][-1]
    if len(hashes) != LAYERS or any(len(h) != 2 for h in hashes):
        raise ValueError("Missing root fingerprints")
    prior = {parent: (hashes, end)}
    report = {
        "script": digest(Path(__file__)),
        "root": anchor,
        "root_tokens": parent,
        "context": config,
        "links": [],
    }
    for (ref, ref_hash), (build, build_hash), (probe, probe_hash) in chain:
        n = ref["identity"]["tokens"]
        args = (build, probe, prefix(info, ids, n), config, tok)
        links = (build_hash, probe_hash)
        prior = check_link(ref, *args, parent, prior, anchor, *links)
        report["links"].append(
            {
                "audit": ref_hash,
                "build": links[0],
                "probe": links[1],
                "from": parent,
                "to": n,
                "layers": len(ref["layer_sha256"]),
                "predictions": ref["predictions"],
            }
        )
        parent, anchor = n, ref_hash
    if a.fresh:
        path, rows = a.fresh
        baseline, fresh_hash = snapshot(path)
        check_link(baseline, *args, 0, {}, None, *links)
        if (
            baseline["branches"] != ref["branches"]
            or baseline["layer_sha256"] != ref["layer_sha256"]
            or baseline["last"] != ref["last"]
        ):
            raise ValueError("Fresh reference differs")
        report["fresh"] = {
            "audit": fresh_hash,
            "suffix_and_private_values": compare_rows(ref, baseline, rows),
        }
    if a.stock:
        original, stock_hash = snapshot(a.stock)
        if (
            count > CONTEXT
            or original["method"] != "stock_mlx_lm"
            or original["identity"] != info
            or len(original["blocks"]) != count // BLOCK
            or original["steps"] != 4
            or original["blocks"][-2] != ref["last"]
        ):
            raise ValueError("Wrong stock comparison")
        branches = [b for b in original["branches"] if b["prefix"] == last]
        report["stock"] = {
            "reference": stock_hash,
            "prefix": last,
            "predictions": verify_choices(branches, ref["branches"]),
            "logits": sum(s["logits_elements"] for b in branches for s in b["scores"]),
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--root-sha256", required=True)
    p.add_argument("--native", type=Path, help="Stock control for a staged root")
    p.add_argument(
        "--link",
        nargs=3,
        type=Path,
        action="append",
        metavar=("AUDIT", "BUILD", "PROBE"),
        required=True,
    )
    p.add_argument(
        "--fresh", nargs=2, type=Path, metavar=("AUDIT", "FINAL_HIDDEN_FILE")
    )
    p.add_argument(
        "--stock",
        type=Path,
        help="Stock control with one extra block to reserve space for probing",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--ids", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Use a fresh output file")
    result = verify(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
