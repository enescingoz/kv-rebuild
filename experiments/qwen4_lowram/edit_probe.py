"""Compare equal-length edits and speculative reads on disposable Qwen4 histories."""

import argparse
import json
import tempfile
from pathlib import Path

from . import live as l
from . import verified_chat
from .decode_index import install
from .edit_delta import compare_suffix
from .paired import native_head
from .rounds import DEMAND
from .weights import digest, raw


def build(net, store, enc, ids):
    cache = [l.empty_cache(i) for i in range(40)]
    for start in range(0, len(ids), 256):
        result = l.run(
            net,
            store,
            cache,
            enc,
            "",
            1,
            inputs=ids[start : start + 256],
            resident_meter=lambda: store.read,
        )
    return cache, result["steps"][0]


def compare(a, b, n, pos):
    sizes = {}
    # Compare every byte of each K/V row, including sign bits.
    counts = []
    recurrent = []
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if i in l.LAYERS:

            def rows(c):
                return l.np.concatenate(
                    [
                        raw(x[:, :, :n]).swapaxes(1, 2).reshape(n, -1)
                        for x in (c.keys, c.values)
                    ],
                    axis=1,
                ).view("uint8")

            if pos is not None:

                def blocks(c):
                    return l.packed(raw(c.keys[:, :, :n]), raw(c.values[:, :, :n]))[
                        pos // 4 :
                    ]

                stats = compare_suffix(blocks(left), blocks(right))
                for key, value in stats.items():
                    sizes[key] = sizes.get(key, 0) + value
            changed = (rows(left) != rows(right)).any(axis=1)
            counts.append(
                [int(changed.sum()), int(changed.argmax()) if changed.any() else None]
            )
        elif any(
            digest(x) != digest(y) for x, y in zip(left.cache, right.cache, strict=True)
        ):
            recurrent.append(i)
    return {
        "suffix": sizes,
        "changed_rows_and_first": counts,
        "changed_recurrent": len(recurrent),
    }


def probe(model, root, n, limit, decode_only=False):
    l.mx.set_cache_limit(384 << 20)
    enc = l.encoder(model)
    st, net = l.load_network(model, root, 12, expert_slots=32)
    try:
        ids = enc.encode_ordinary(
            "".join(
                f"Station {i} approved train {i * 17} at gate blue.\n"
                for i in range(n // 4)
            )
        )[:n]
        assert len(ids) == n
        base, step = build(net, st, enc, ids)
        for pos in () if decode_only else (None, n // 8, n - 32):
            edit = ids.copy()
            if pos is not None:
                edit[pos] = enc.encode_ordinary(
                    " red" if ids[pos] != enc.encode_ordinary(" red")[0] else " blue"
                )[0]
            other, end = build(net, st, enc, edit)
            delta = compare(base, other, n, pos)
            same = step["logits_sha256"] == end["logits_sha256"]
            print(
                json.dumps(dict(n=n, edit=pos, same_logits=same, **delta)), flush=True
            )
            if any(
                count and first < (n if pos is None else pos)
                for count, first in delta["changed_rows_and_first"]
            ):
                raise ArithmeticError("Unchanged prefix diverged")
            if pos is None and (not same or delta["changed_recurrent"]):
                raise ArithmeticError("Replay control failed")
            del other
        for i in l.LAYERS:
            install(net.model.layers[i].self_attn.indexer)
        pending = step["token"]
        l.checkpoint(root, st, base, ids, pending, 0)
        draft = native_head(st, net)
        failed = False
        with l.selected_attention():
            for prompt in (
                "Write a 200-word story about these trains.",
                "Write a Python parser for this log with tests.",
            ):
                inputs = l.turn_input(enc, prompt, pending)
                sig = None
                for paired in (False, True):
                    cache, *_ = l.restore(root, st)
                    extra = {"draft": draft, "head": "dual"} if paired else {}
                    run = verified_chat.run if paired else l.run
                    result = run(
                        net,
                        st,
                        cache,
                        enc,
                        prompt,
                        limit,
                        inputs=inputs,
                        emit=lambda t: None,
                        **extra,
                    )
                    steps = result["steps"]
                    got = [
                        (s["token"], s["hidden_sha256"], s["logits_sha256"])
                        for s in steps
                    ]
                    mismatch = {}
                    if sig is not None:
                        for j, name in enumerate(("token", "hidden", "logits")):
                            mismatch[name] = next(
                                (
                                    i
                                    for i, (x, y) in enumerate(zip(sig, got))
                                    if x[j] != y[j]
                                ),
                                None,
                            )
                        mismatch["length"] = len(sig) != len(got)
                        failed |= mismatch["length"] or any(
                            mismatch[k] is not None
                            for k in ("token", "hidden", "logits")
                        )
                    sig = got
                    rounds = result.get("rounds", steps[1:])
                    print(
                        json.dumps(
                            {
                                "prompt": prompt,
                                "first_difference": mismatch,
                                "paired": paired,
                                "steps": len(sig),
                                "passes": len(rounds),
                                "rate": result["decode_visible_per_s"],
                                "peak": l.peak_bytes(),
                                "expert_file": sum(
                                    r["expert_file_bytes"] for r in rounds
                                ),
                                "expert_request": sum(
                                    r.get("expert_union_bytes", DEMAND) for r in rounds
                                ),
                                "kv": sum(
                                    r["kv_union_bytes"] if paired else r["kv_bytes"]
                                    for r in rounds
                                ),
                            }
                        ),
                        flush=True,
                    )
        if failed:
            raise ArithmeticError("Decode diverged")
    finally:
        st.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()
    if args.length < 4096 or args.length % 256 or args.limit < 2:
        parser.error("Use a multiple of 256 >=4096 and at least two predictions")
    with tempfile.TemporaryDirectory() as tmp:
        probe(args.model, Path(tmp), args.length, args.limit, args.decode_only)
