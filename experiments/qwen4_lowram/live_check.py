"""Compare a growing live chat with uninterrupted in-memory QSA on the same model."""

import argparse
import tempfile
from pathlib import Path

import mlx.core as mx

from .corpus import END, START, encoder
from .live import checkpoint, restore
from .query import load_network, run
from .reader import SelectedCache, selected_attention
from .turns import turn_input
from .weights import empty_cache


def check(model, root):
    mx.set_cache_limit(256 << 20)
    enc = encoder(model)
    store, net = load_network(model, root, 4, expert_slots=16)
    try:
        control = [empty_cache(i) for i in range(40)]
        cache, tape, pending, slot = restore(root, store)
        matched = 0
        with selected_attention():
            for turn in range(10):
                prompt = "My code is TEAL-639. " if turn == 0 else ""
                if turn < 9:
                    prompt += (" blue gold red" * 309) + ". Reply OK."
                else:
                    prompt = "What is my code?"
                ids = (
                    turn_input(enc, prompt, pending)
                    if turn
                    else START + enc.encode_ordinary(prompt) + END
                )

                def reply(cc, prompt=prompt, turn=turn, ids=ids):
                    return run(
                        net,
                        store,
                        cc,
                        enc,
                        prompt,
                        10 if turn == 9 else 2,
                        inputs=ids,
                        resident_meter=None
                        if isinstance(cc[3], SelectedCache)
                        else lambda: store.read,
                    )

                expected = reply(control)
                got = reply(cache)

                def signatures(row):
                    return [
                        (s["token"], s["hidden_sha256"], s["logits_sha256"])
                        for s in row["steps"]
                    ]

                if signatures(expected) != signatures(got):
                    raise ArithmeticError(f"Prediction mismatch at turn {turn + 1}")
                matched += len(got["steps"])
                tokens = [s["token"] for s in got["steps"]]
                tape.extend(ids + tokens[:-1])
                pending = tokens[-1]
                cache, slot = checkpoint(root, store, cache, tape, pending, slot)
                if turn % 2 == 0:
                    cache, restored, last, slot = restore(root, store, verify=True)
                    if restored != tape or last != pending:
                        raise ValueError("Damaged turn")
                print(
                    f"{turn + 1} turns · {len(tape)} positions · {matched} matched · {got['answer']!r}",
                    flush=True,
                )
    finally:
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().model, Path(tmp))
