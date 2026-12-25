"""Check sustained greedy decoding by replaying only the generated tail independently."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from cone import Tape
from dense_reference import BLOCK, CONTEXT, digest, identity
from first_reply import CheckedArchive
from full_reference import settings
from guided_draft import Collector, predict
from native import DEFAULT_MODEL
from packed_kv import codec
from page_holdout import reference
from prefix_audit import control_hashes, pinned_stage, staged_endpoints
from staged_dense import head
from time_check import fingerprint

SEED = 765811


def unseen(tape, n, width=37):
    if not n > 0 or tape.size - n < width or not 1 <= width <= BLOCK:
        raise ValueError("Need an unseen prompt beyond the measured prefix")
    rng = np.random.default_rng(SEED)
    at = int(rng.integers(n, tape.size - width + 1))
    return at, tape.read(at, at + width).tolist()


def trace(prompt, scores):
    if not scores or not prompt or len(prompt) + len(scores) - 1 > BLOCK:
        raise ValueError("Invalid continuation length")
    if any(type(r["token"]) is not int or r["token"] < 0 for r in scores):
        raise ValueError("Invalid proposed token")
    # The input to each prediction contains *only* earlier greedy choices.
    return [prompt, *[[row["token"]] for row in scores[:-1]]]


def compare(scores, control, timing):
    count = len(scores)
    if not count or count != len(control):
        raise ValueError("Incomplete control")
    matches = [
        i for i, (x, y) in enumerate(zip(scores, control, strict=True)) if x != y
    ]
    rounds = timing["rounds"]
    accepted = sum(r["accepted"] for r in rounds)
    attempted = sum(r["drafted"] for r in rounds)
    reads = timing["scans"]
    if (
        reads != len(rounds) + 1
        or accepted + reads != count
        or any(not 0 <= r["accepted"] <= r["drafted"] for r in rounds)
    ):
        raise ValueError("Invalid acceptance counts")
    return {
        "steps": count,
        "drafted": attempted,
        "accepted": accepted,
        "matched": len(scores) - len(matches),
        "first_mismatch": matches[0] if matches else None,
        "greedy_token_matches": sum(
            x["token"] == y["token"] for x, y in zip(scores, control, strict=True)
        ),
        "candidate_sha256": fingerprint(scores),
        "control_sha256": fingerprint(control),
        "tokens_per_scan": count / reads,
        "logits_compared": sum(r["logits_elements"] for r in control),
        "hidden_compared": sum(r["hidden_elements"] for r in control),
        "distinct_predictions": len({r["token"] for r in scores}),
        "passed": not matches,
    }


def verified_layers(a, build, info, config, ids):
    """Bind the independent computation before asking for any proposed tokens."""
    audit = json.loads(a.audit.read_bytes())
    hashes = control_hashes(audit, info, config)
    if hashes != [r["kv_sha256"] for r in build["segments"][-1]["layers"]]:
        raise ValueError("Independent reference mismatch")
    if audit.get("method") == "stock_layer_audit":
        if a.native or a.control_sha256 or a.probe:
            raise ValueError("Staged options require a staged reference")
        if audit["build_sha256"] != digest(a.build):
            raise ValueError("Different audited build")
        return hashes, {}
    base = pinned_stage(audit, digest(a.audit), a.control_sha256, a.native, info, ids)
    if not a.probe:
        raise ValueError("Need the staged suffix replay")
    probe = json.loads(a.probe.read_bytes())
    if (
        probe["build_sha256"] != digest(a.build)
        or probe["identity"] != info
        or not probe["after_all_tokens"]
        or probe["method"] != "split"
    ):
        raise ValueError("Different suffix replay")
    staged_endpoints(audit, base, build, probe)
    return hashes, {
        "native_sha256": digest(a.native),
        "probe_sha256": digest(a.probe),
    }


def run(a):
    mx.set_cache_limit(8 << 20)
    config = settings(a.model)
    codec()
    build = json.loads(a.build.read_bytes())
    tape = Tape((a.directory / "history.qbc").read_bytes())
    n = build["tokens_verified"]
    if (
        tape.size != build["target_tokens"]
        or not 2048 <= n <= 1048576
        or not 1 <= a.rows <= min(n, 16384)
    ):
        raise ValueError("Unexpected prefix or row budget")
    ids = tape.read(0, n)
    info = identity(a.model, Tape.build([ids]), ids)
    if info != build["identity"]:
        raise ValueError("Different model or input")
    hashes, parents = verified_layers(a, build, info, config, ids)
    offset, prompt = unseen(tape, n)
    capacity = n + len(prompt) + a.steps - 1
    if capacity > CONTEXT and not a.extrapolate:
        raise ValueError("Use explicit --extrapolate")
    with ThreadPoolExecutor(4) as pool:
        archive = CheckedArchive(a.directory, build, pool, True)
        if archive.size != n:
            raise ValueError("Unexpected archive length")
        with Collector(capacity) as space:
            scores, cost = predict(
                a.model,
                head(a.model),
                archive,
                space,
                prompt,
                a.rows,
                a.steps,
                a.lookahead,
            )
        del space
    print("generated", len(scores), "steps in", cost["scans"], "scans", flush=True)
    mx.clear_cache()
    start = perf_counter()
    expected = reference(a.directory, a.model, info, hashes, [trace(prompt, scores)])[0]
    return {
        "identity": info,
        "context": config,
        "extrapolated": capacity > CONTEXT,
        "seed": SEED,
        "prompt_offset": offset,
        "prompt_width": len(prompt),
        "prompt_sha256": fingerprint(prompt),
        "history_sha256": digest(a.directory / "history.qbc"),
        "build_sha256": digest(a.build),
        "audit_sha256": digest(a.audit),
        **parents,
        "scripts": {
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in (
                "guided_continuation",
                "guided_draft",
                "packed_draft",
                "page_holdout",
                "prefix_audit",
                "full_reference",
            )
        },
        "rows": a.rows,
        "lookahead": a.lookahead,
        "packed_bytes_per_scan": archive.packed_bytes,
        "candidate": cost,
        "reference_s": perf_counter() - start,
        "reference_scans": 2,
        "reference_validation_bytes": archive.packed_bytes,
        "reference_decode_bytes": archive.packed_bytes,
        "comparison": compare(scores, expected, cost),
        "peak_mlx_bytes": mx.get_peak_memory(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "build", "audit", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--native", type=Path, help="Stock parent for a staged control")
    p.add_argument("--probe", type=Path, help="After-prefix probe for that build")
    p.add_argument("--control-sha256", help="Pinned digest of the staged audit")
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--lookahead", type=int, default=3)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--extrapolate", action="store_true")
    a = p.parse_args()
    if a.out.exists() or not 4 <= a.steps <= 64 or not 1 <= a.lookahead <= 8:
        p.error("Use 4 to 64 steps, 1 to 8 drafts and a new report path")
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["comparison"])
    if not result["comparison"]["passed"]:
        raise SystemExit(1)
