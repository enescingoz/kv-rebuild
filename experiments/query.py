"""Greedy completion in a new process using only Qwen and a KV snapshot."""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

from native import DEFAULT_MODEL, SINK, SLOTS, WIDTH, generate, load_model, load_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "prompts", nargs="*", help="Omit for JSON strings on stdin, one per line"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument(
        "--drop-spans",
        action="store_true",
        help="Ablate the five retained spans from a rare-policy export",
    )
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if not args.snapshot.is_file():
        parser.error("Pass a local file generated with experiment.py --save PATH")
    if not args.prompts and sys.stdin.isatty():
        parser.error("Supply a prompt or pipe JSON strings on stdin")
    mx.set_cache_limit(64 << 20)
    state = load_state(args.snapshot)
    if args.drop_spans:
        if not SINK + SLOTS * WIDTH < state.size <= SINK + (SLOTS + 1) * WIDTH:
            parser.error("Invalid size for a rare-policy export")
        state = state.gather([*range(SINK), *range(SINK + SLOTS * WIDTH, state.size)])
    mx.eval(state.kv)
    model, tokenizer = load_model(args.model)
    prompts = args.prompts or (json.loads(line) for line in sys.stdin if line.strip())
    for prompt in prompts:
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            parser.error("Please supply a nonempty prompt")
        try:
            reply = generate(model, state, ids, args.tokens)
        except ValueError as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    "prompt": prompt,
                    "reply": tokenizer.decode(reply),
                    "cached_positions": state.size,
                    "bytes": state.nbytes,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
