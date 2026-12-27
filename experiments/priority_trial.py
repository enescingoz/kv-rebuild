"""Measure a causal priority tree. Read independent answers only after generation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from cone import Tape
from continuation_reference import (
    EOS,
    EXTENDED_PROMPTS,
    EXTENDED_STEPS,
    PROMPTS,
    REQUEST_SUITES,
    audit,
    audit_extended,
    audit_requests,
)
from decode_reference import RUNS, STEPS, TOKENS
from dense_archive import DenseArchive
from dense_reference import digest
from dense_session import describe
from experiment import encode
from footprint import peak_bytes
from kv_benchmark import FIRST, LAST, SPEED
from native import DEFAULT_MODEL
from prefix_trial import SOURCES, CheckedPrefix
from priority_verify import PriorityReader
from resident_kv import load_qwen
from segment_metal import TILE_CHOICES

SUITES = {
    "code": ((SPEED,), STEPS),
    "boundary": (PROMPTS, STEPS),
    "extended": (EXTENDED_PROMPTS, EXTENDED_STEPS),
    **REQUEST_SUITES,
}


def until_stop(scores, stop):
    if stop is None:
        return scores
    for i, row in enumerate(scores):
        if row["token"] == stop:
            return scores[: i + 1]
    return scores


def validate(report, control):
    n = report["identity"]["tokens"]
    cases = report["cases"]
    requests = report["suite"] in REQUEST_SUITES
    prompts, steps = SUITES[report["suite"]]
    if len(cases) != len(prompts):
        raise ValueError("Missing or extra prompts")
    stop = report.get("stop_id")
    if requests and stop is None:
        raise ValueError("Requests must respect end tokens")
    if stop is not None and (
        stop != EOS
        or report["suite"] not in ("extended", *REQUEST_SUITES)
        or n != TOKENS
    ):
        raise ValueError("Stop controls require extended or stopped 2M requests")
    if control["manifest_sha256"] != report["manifest_sha256"]:
        raise ValueError("Different KV archive")
    if n in (FIRST, LAST):
        if (
            control["mode"] != "stock"
            or control["tokens"] != n
            or control["input_sha256"] != report["identity"]["input_sha256"]
            or len(cases) != 1
        ):
            raise ValueError("Wrong stock reference")
        target = control["ids"][:STEPS], control["logits"][:STEPS]
        scores = cases[0]["scores"]
        if (
            [s["token"] for s in scores],
            [s["logits_sha256"] for s in scores],
        ) != target:
            raise ValueError("Stock continuation mismatch")
        return
    if (
        control["identity"] != report["identity"]
        or control["build_sha256"] != report["build_sha256"]
    ):
        raise ValueError("Different verified prefix")
    if report["suite"] in ("extended", *REQUEST_SUITES):
        source = RUNS / f"dynamic/reference-{n}.json"
        if (
            n != TOKENS
            or control["steps"] != steps
            or digest(source) != control["anchor_sha256"]
        ):
            raise ValueError("Invalid continuation anchor")
        anchor = json.loads(source.read_bytes())
        if requests:
            audit_requests(control, anchor, suite=report["suite"])
        else:
            audit_extended(control, anchor)
        baselines = control["cases"]
    elif report["suite"] == "boundary":
        if n != TOKENS:
            raise ValueError("Only the full prefix has the boundary controls")
        source = RUNS / f"research/audit-{n}.json"
        if digest(source) != control["audit_sha256"]:
            raise ValueError("Changed anchor")
        audit(control, json.loads(source.read_bytes()))
        baselines = control["cases"]
    else:
        baselines = [control]
    for trial, reference in zip(cases, baselines, strict=True):
        if (
            (not requests and len(reference["scores"]) != steps)
            or trial["scores"] != until_stop(reference["scores"], stop)
            or any(trial[k] != reference[k] for k in ("prompt_sha256", "prompt_tokens"))
        ):
            raise ValueError("Stock continuation mismatch")


def trial(
    directory,
    n,
    suite,
    pool,
    width,
    fan,
    temperature,
    *,
    segments=False,
    buffers=3,
    tiled=False,
    pipeline=False,
    large=False,
    band=0,
    rank_rows=0,
    table_verify=False,
    tile_rows=None,
    until_eos=False,
    joint=False,
    overlap=False,
    pilot_file=None,
    spread=False,
):
    overlap = overlap or spread
    joint = joint or overlap or pilot_file is not None
    pipeline = pipeline or large or bool(rank_rows) or joint
    mx.set_cache_limit(8 << 20)
    t = perf_counter()
    if n in (FIRST, LAST):
        tape = Tape((directory / "input.qbc").read_bytes())
        info = describe(DEFAULT_MODEL, tape)
        archive = DenseArchive(directory, info)
        metadata = {
            "identity": info,
            "manifest_sha256": digest(directory / "manifest.json"),
        }
    else:
        if pipeline:
            from prompt_archive import PromptArchive

            archive = PromptArchive(directory, n, pool)
        else:
            archive = CheckedPrefix(directory, n, pool)
        metadata = {
            "identity": archive.identity,
            "manifest_sha256": archive.manifest_sha256,
            "packed_bytes": archive.packed_bytes,
            "build_sha256": archive.build_sha256,
        }
    if archive.size != n:
        raise ValueError("Invalid session length")
    if segments or tiled or pipeline or table_verify or tile_rows is not None:
        from tokenizers import Tokenizer

        from segment_verify import SegmentReader

        if n not in (FIRST, LAST):
            tape = Tape((directory / "history.qbc").read_bytes())
        tokenizer = Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))
        if joint:
            from joint_prompt import JointReader

            reader = JointReader(
                archive,
                pool,
                tape.read(0, n),
                buffers,
                rank_rows=rank_rows or 65536,
                band=band or 16384,
                tile_rows=tile_rows or 65536,
                overlap=overlap,
                pilot_file=pilot_file,
                spread=spread,
            )
            metadata["pilot"] = reader.pilot
        else:
            reader = SegmentReader(
                archive,
                pool,
                tape.read(0, n),
                buffers,
                tiled=tiled,
                pipeline=pipeline,
                large=large,
                band=band,
                rank_rows=rank_rows,
                table_verify=table_verify,
                tile_rows=tile_rows,
            )
    else:
        model, tokenizer = load_qwen(DEFAULT_MODEL)
        reader = PriorityReader(archive, model)
    until_eos = until_eos or suite in REQUEST_SUITES
    if until_eos:
        if (
            suite not in ("extended", *REQUEST_SUITES)
            or n != TOKENS
            or tokenizer.token_to_id("<|endoftext|>") != EOS
        ):
            raise ValueError("Unexpected suite, model or end token")
        metadata["stop_id"] = EOS
    setup = perf_counter() - t
    print("opened", n, round(setup, 2), peak_bytes(), flush=True)
    cases = []
    prompts, steps = SUITES[suite]
    for i, q in enumerate(prompts):
        prompt = encode(tokenizer, q)
        emitted = []
        start = perf_counter()

        def progress(batch, emitted=emitted, i=i, start=start):
            emitted.extend(batch)
            print(
                i,
                len(emitted),
                round(perf_counter() - start, 3),
                peak_bytes(),
                flush=True,
            )

        case = reader.generate(
            prompt,
            steps,
            width,
            fan,
            temperature,
            on_tokens=progress,
            stop_ids=(EOS,) if until_eos else (),
        )
        end = emitted.index(EOS) + 1 if until_eos and EOS in emitted else steps
        if len(emitted) != end or emitted != [s["token"] for s in case["scores"]]:
            raise ValueError("Incorrect streamed tokens")
        case.update(
            prompt=i,
            prompt_tokens=len(prompt),
            prompt_sha256=sha256(np.asarray(prompt, dtype="<u4").tobytes()).hexdigest(),
        )
        cases.append(case)
    if pipeline and hasattr(archive, "checks"):
        if not archive.checks.sealed:
            raise ValueError("Unverified packed history")
        metadata.update(
            checked_during_prompt=len(archive.checks.checked),
            checked_bytes=archive.packed_bytes,
        )
    return {
        **metadata,
        "suite": suite,
        "setup_s": setup,
        "peak_bytes": peak_bytes(),
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("tokens", type=int, choices=[FIRST, LAST, *SOURCES])
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--fan", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument(
        "--segments",
        action="store_true",
        help="Verify with bounded disk buffers and a first-layer table",
    )
    p.add_argument(
        "--tiled",
        action="store_true",
        help="Use the segmented reader with 16K GPU tiles and deferred weight loading",
    )
    p.add_argument(
        "--pipeline",
        action="store_true",
        help="Use tiled verification, overlap prompt reads and hash packed segments during the first pass",
    )
    p.add_argument(
        "--large",
        action="store_true",
        help="Use a larger pipelined draft sample with up to 32 candidate nodes",
    )
    p.add_argument(
        "--refresh-band",
        type=int,
        choices=(4096, 16384),
        help="Update proposals from each band of historical rows using the verified root query. Enables wide trees",
    )
    p.add_argument(
        "--fused-rank",
        type=int,
        choices=(32768, 65536),
        default=0,
        metavar="ROWS",
        help="Batch draft selection. Retain 32768 or 65536 rows per head, double in layers 1–7. Enables wide trees",
    )
    p.add_argument(
        "--verify-table",
        action="store_true",
        help="Verify layer zero with its checked projection table on each decode round",
    )
    p.add_argument(
        "--tile-rows",
        type=int,
        choices=TILE_CHOICES,
        help="Positions per GPU dispatch during verification. Implies --tiled",
    )
    p.add_argument("--buffers", type=int, choices=range(2, 9), default=3)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument(
        "--boundary", action="store_const", dest="suite", const="boundary"
    )
    suite.add_argument(
        "--requests",
        action="store_const",
        dest="suite",
        const="requests",
        help="One anchor and eight new prompts until EOS or 16 predictions",
    )
    suite.add_argument(
        "--requests32",
        action="store_const",
        dest="suite",
        const="requests32",
        help="A second set of eight prompts and the anchor, through EOS or 32 predictions",
    )
    suite.add_argument(
        "--extended",
        action="store_const",
        dest="suite",
        const="extended",
        help="Run the 64-position test on four prompts",
    )
    p.add_argument(
        "--until-eos",
        action="store_true",
        help="End each extended request at Qwen’s first verified end token",
    )
    p.add_argument(
        "--joint",
        action="store_true",
        help="Warm a sample from history once, then check the prompt and first guesses together",
    )
    p.add_argument(
        "--overlap",
        action="store_true",
        help="Submit prompt, live KV sampling and draft verification together. Implies --joint",
    )
    p.add_argument(
        "--pilot-file",
        type=Path,
        help="Save a private historical draft sample once and reuse it on later launches. Implies --joint",
    )
    p.add_argument(
        "--spread-pilot",
        action="store_true",
        help="Rank KV with 24 evenly spaced tokens from history. Implies --overlap",
    )
    p.add_argument("--control", type=Path)
    p.set_defaults(suite="code")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new report filename")
    n = args.tokens
    if args.until_eos and args.suite not in ("extended", *REQUEST_SUITES):
        p.error("--until-eos requires --extended, --requests or --requests32")
    if args.suite != "code" and n != TOKENS:
        p.error("Multi-prompt suites require the verified 2M prefix")
    if n in (FIRST, LAST):
        ref = RUNS / f"reader/parity-stock-{n}.json"
    elif args.suite in REQUEST_SUITES:
        ref = RUNS / f"dynamic/{args.suite}-stock-{n}.json"
    elif args.suite == "extended":
        ref = RUNS / f"dynamic/extended-{n}.json"
    elif args.suite == "boundary":
        ref = RUNS / f"dynamic/continuations-{n}.json"
    else:
        ref = RUNS / f"dynamic/reference-{n}.json"
    ref = args.control or ref
    if not ref.exists():
        p.error("Missing independent reference")
    with ThreadPoolExecutor(4) as pool:
        report = trial(
            args.directory,
            n,
            args.suite,
            pool,
            args.width,
            args.fan,
            args.temperature,
            segments=args.segments,
            buffers=args.buffers,
            tiled=args.tiled,
            pipeline=args.pipeline,
            large=args.large or args.refresh_band is not None,
            band=args.refresh_band or 0,
            rank_rows=args.fused_rank,
            table_verify=args.verify_table,
            tile_rows=args.tile_rows,
            until_eos=args.until_eos,
            joint=args.joint,
            overlap=args.overlap,
            pilot_file=args.pilot_file,
            spread=args.spread_pilot,
        )
    validate(report, json.loads(ref.read_bytes()))
    report["reference_sha256"] = digest(ref)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for row in report["cases"]:
        print(
            "matched",
            len(row["scores"]),
            len(row["rounds"]) + 1,
            round(row["decode_tps"], 4) if row["decode_tps"] is not None else None,
            report["peak_bytes"],
        )
