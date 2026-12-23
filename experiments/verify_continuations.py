"""Check on-demand replay against one uninterrupted forward pass from token zero."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from check_seek import (
    N,
    build_and_check,
    run_identity,
    save_progress,
    state_digest,
    step,
)
from cone import PAGE, Tape, carry, seek
from direct_seek import compare, peak_rss
from native import DEFAULT_MODEL, State, load_model
from pages import STEP


def verify(model, tape: Tape, steps, record):
    """A replay or a generated continuation must never feed the reference stream."""
    if tape.size % PAGE:
        raise ValueError("Expected complete pages")
    targets = {1, 8, 16, 32, 48, tape.size // PAGE}
    state = State()
    started = perf_counter()
    checks = []
    for page in range(1, tape.size // PAGE + 1):
        stop = page * PAGE
        for ids in tape.read(stop - PAGE, stop).reshape(-1, STEP):
            reference = step(model, state, ids)
            state = carry(reference[1])
        if page in targets:
            # Freeze the reference's carry before either decoder consumes it.
            before = state_digest(state)
            block = stop // STEP - 1
            start = perf_counter()
            actual = seek(model, tape, block)
            elapsed = perf_counter() - start
            result = compare(model, tape, block, actual, reference, "sequential", steps)
            del actual
            if state_digest(state) != before:
                raise ValueError("Validation altered the reference stream")
            result.update(seek_s=elapsed, carry_sha256=before)
            checks.append(result)
        passed = all(
            check[key + "_unequal"] == 0
            for check in checks
            for key in ("kv", "hidden", "greedy", "logits")
        )
        record(
            {
                "tokens_processed": stop,
                "complete": stop == tape.size,
                "elapsed_s": perf_counter() - started,
                "peak_mlx_bytes": mx.get_peak_memory(),
                "peak_rss_bytes": peak_rss(),
                "checks": checks.copy(),
                "passed_so_far": passed,
            }
        )
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=N)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (
        not 1 <= args.steps <= STEP
        or args.tokens % PAGE
        or not PAGE <= args.tokens <= N
    ):
        p.error("Use 1–64 steps and 1–64 complete pages of 65536 tokens")
    path = args.out
    progress = path.with_suffix(".progress.json")
    if path.exists() or progress.exists() or not path.parent.is_dir():
        p.error("Choose an unused report and progress path in an existing folder")
    mx.set_cache_limit(64 << 20)
    model, tok = load_model(args.model)
    tape, storage = build_and_check(tok, "python", args.tokens)
    identity = run_identity(args.model, tape, args.tokens)

    for script in ("direct_seek.py", "verify_continuations.py"):
        identity["code"][script] = sha256(
            Path(__file__).with_name(script).read_bytes()
        ).hexdigest()

    def record(status):
        save_progress(
            progress,
            {"identity": identity, "storage": storage, "steps": args.steps, **status},
        )
        print(
            status["tokens_processed"],
            "tokens",
            len(status["checks"]),
            "checks",
            round(status["elapsed_s"], 2),
            "s",
            "OK" if status["passed_so_far"] else "MISMATCH",
            flush=True,
        )

    passed = verify(model, tape, args.steps, record)
    with path.open("x") as dest:
        json.dump(json.loads(progress.read_text()), dest, indent=2)
        dest.write("\n")
    progress.unlink()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
