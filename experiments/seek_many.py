"""Stream exact local KV and hidden states for clustered or isolated block addresses."""

import argparse
import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx
import numpy as np

from check_seek import N, build_and_check, different, step
from cone import _frontier, carry, seek
from native import DEFAULT_MODEL, LAYERS, SINK, State, load_model
from pages import STEP, TAIL


@dataclass(frozen=True)
class Move:
    block: int
    gap: int  # Zero starts a new independent seek.

    @property
    def depths(self):
        """Intermediate blocks need only K,V at their deepest required layer."""
        return range(LAYERS + 2 - self.gap, LAYERS + 1)


def plan(tape, blocks):
    """Validate the entire set before doing model work. Visit each block once."""
    targets = set()
    for b in blocks:
        if isinstance(b, bool) or not isinstance(b, Integral):
            raise TypeError("Expected integer block indices")
        if not 0 <= int(b) < tape.size // STEP:
            raise IndexError("Seek requires a complete block")
        targets.add(int(b))
    moves = []
    previous = None
    for b in sorted(targets):
        gap = b - previous if previous is not None else 0
        moves.append(Move(b, gap if gap <= LAYERS else 0))
        previous = b
    return moves


def _advance(model, tape, move, state):
    stop = (move.block + 1) * STEP
    ids = tape.read(stop - move.gap * STEP, stop).reshape(-1, STEP)
    if move.gap > 1:
        sinks = state.gather(np.arange(SINK))
        past = state.kv
        for depth, row in zip(move.depths, ids[:-1], strict=True):
            past = _frontier(model, past, sinks, row, depth)
        state = State(past, SINK + TAIL)
    return step(model, state, ids[-1])


def seek_many(model, tape, blocks):
    """Yield (block, (hidden, full KV)) once per distinct block in ascending order.

    Consume each result as it arrives to keep tensor memory independent of the
    number of targets. The planner stores only addresses and gaps.
    """
    moves = plan(tape, blocks)
    state = None
    for i, move in enumerate(moves):
        if state is None:
            result = seek(model, tape, move.block)
        else:
            result = _advance(model, tape, move, state)
        yield move.block, result
        reuse = i + 1 < len(moves) and moves[i + 1].gap
        state = carry(result[1]) if reuse else None
        del result


def work(moves):
    """Count model positions, full attention/MLP layers and K,V-only final layers."""
    positions = attention = partial = restarts = 0
    for move in moves:
        if move.gap:
            full, depths = 1, move.depths
        else:
            restarts += 1
            if move.block <= LAYERS:
                full, depths = move.block + 1, ()
            else:
                full, depths = 2, range(1, LAYERS + 1)
        positions += (full + len(depths)) * STEP
        attention += full * LAYERS + sum(d - 1 for d in depths)
        partial += len(depths)
    return {
        "seeks": restarts,
        "positions": positions,
        "full_block_layers": attention,
        "kv_only_block_layers": partial,
    }


def paired(model, tape, blocks, repeats):
    moves = plan(tape, blocks)
    independent = [Move(m.block, 0) for m in moves]
    rows = []
    for trial in range(repeats):
        stream = seek_many(model, tape, blocks)
        series = []
        for i, move in enumerate(moves):
            # Both implementations synchronize before returning. Compare outside
            # the timed regions and alternate who goes first on each block.
            record = {"block": move.block}
            first = (i + trial) % 2 == 0
            record["independent_first"] = first
            for solo in [first, not first]:
                start = perf_counter()
                if solo:
                    ref = seek(model, tape, move.block)
                    record["independent_s"] = perf_counter() - start
                else:
                    b, actual = next(stream)
                    record["planned_s"] = perf_counter() - start
                    if b != move.block:
                        raise RuntimeError("Unexpected block order")
            errors = different(actual, ref)
            record.update(
                kv_elements=actual[1].nbytes // 2,
                hidden_elements=actual[0].size,
                kv_unequal=sum(errors[:-1]),
                hidden_unequal=errors[-1],
            )
            series.append(record)
            del ref, actual
        rows.append(series)
        stream.close()
    medians = {
        key: median(sum(row[key] for row in series) for series in rows)
        for key in ("independent_s", "planned_s")
    }
    return {
        "independent": work(independent),
        "planned": work(moves),
        "median_batch_seconds": medians,
        "speedup": medians["independent_s"] / medians["planned_s"],
        "trials": rows,
    }


def run(args):
    mx.set_cache_limit(64 << 20)
    model, tok = load_model(args.model)
    tape, storage = build_and_check(tok, "python", args.tokens)
    total = tape.size // STEP
    cases = {
        "clustered": [total // 2 - 1 + i for i in (0, 1, 2, 4, 7, 11)],
        "dispersed": [total * i // 6 - 1 for i in range(1, 7)],
    }
    # Exercise both paths before collecting measurements.
    for _ in seek_many(model, tape, [50, 51, 53]):
        pass
    del _
    data = {
        "storage": storage,
        "model": args.model.name,
        "mlx": mx.__version__,
        "contended": args.contended,
        "passed": True,
    }
    for name, blocks in cases.items():
        result = paired(model, tape, blocks, args.repeats)
        data[name] = result
        if any(
            r["kv_unequal"] or r["hidden_unequal"]
            for trial in result["trials"]
            for r in trial
        ):
            data["passed"] = False
        print(name, result["median_batch_seconds"], flush=True)
    data["peak_mlx_bytes"] = mx.get_peak_memory()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokens", type=int, default=N)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--contended", action="store_true", help="Flag shared GPU use in the report"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 65536 <= args.tokens <= N or args.tokens % STEP or args.repeats < 1:
        parser.error(
            "Use a multiple of 64 from 65536 through 4194304 and positive repeats"
        )
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("Choose a new file in an existing directory")
    report = run(args)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    if not report["passed"]:
        raise SystemExit("Bitwise comparison failed")
