"""Independent Qwen4 checks with every expert and all historical K/V present.

The direct control consumes the original token sequence using the installed
LanguageModel. The continuation control starts at an explicitly named snapshot
and checks a candidate transcript, one real model step at a time. It does not
call the candidate's routing, KV selector, attention dispatcher or packing code.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from footprint import peak_bytes

from .build import get_recurrent, log, recurrent
from .corpus import LIMIT, STOP, ask, encoder, history, question
from .history import CHUNK, LAYERS, path_for, read_report, report_path, save_json, sha
from .weights import (
    MODEL,
    REVISION,
    Store,
    digest,
    empty_cache,
    lang,
    raw,
    state_digests,
)


class Step:
    """Force completion before the runtime drops this fully populated layer."""

    def __init__(self, layer):
        self.layer = layer
        self.is_linear = layer.is_linear

    def __call__(self, *args, **kwargs):
        z = self.layer(*args, **kwargs)
        mx.eval(z, kwargs["cache"].state)
        return z


class FullLayers:
    def __init__(self, st):
        self.st = st

    def __len__(self):
        return self.st.c.num_hidden_layers

    def __iter__(self):
        for i in range(len(self)):
            yield Step(self.st.layer(i))


def outputs(hidden, logits, offset):
    scores = logits[:, -1:]
    if not mx.all(mx.isfinite(scores)).item():
        raise ArithmeticError("Non-finite reference")
    tok = int(mx.argmax(scores).item())
    return {
        "token": tok,
        "stop": tok in STOP,
        "offset": offset,
        "hidden_sha256": digest(hidden[:, -1:]),
        "logits_sha256": digest(scores),
    }


def direct(st, enc, n, limit):
    ids, _ = history(enc, n)
    layers = FullLayers(st)
    net = st.model(layers)
    if net._supports_batch_invariant_decode():
        raise RuntimeError("Unexpected runtime or checkpoint")
    cache = [empty_cache(i) for i in range(40)]
    rows = {}
    start = time.perf_counter()
    for a in range(0, n, CHUNK):
        x = mx.array(ids[a : a + CHUNK].astype("<i4"))[None]
        out = net(x, cache=cache, return_hidden=True, skip_logits=True)
        z = out.hidden_states[0]
        end = a + x.shape[1]
        rows[str(end)] = digest(z)
        log("direct reference", end, rows[str(end)][:12])
    report = {
        "prefix_sha256": sha(ids),
        "hidden": rows,
        "state": [state_digests(c) for c in cache],
        "prefill_seconds": time.perf_counter() - start,
    }
    prompt = question("emerald")
    text = ask(enc, prompt)
    steps = []
    for _ in range(limit):
        output = net(
            mx.array(text, dtype=mx.int32)[None],
            cache=cache,
            return_hidden=True,
            logits_to_keep=1,
        )
        step = outputs(output.hidden_states[0], output.logits, cache[3].offset)
        steps.append(step)
        if step["stop"]:
            break
        text = [step["token"]]
    report["results"] = [{"prompt": prompt, "steps": steps}]
    return report


def dense_cache(root, i, n, room):
    """Read all positions in order. Rebuild pooled keys from the raw index."""
    cache = lang.QSAKVCache()
    cache.keys = mx.zeros((1, 2, n + room, 256), dtype=mx.bfloat16)
    cache.values = mx.zeros_like(cache.keys)
    mx.eval(cache.keys, cache.values)
    with path_for(root, i, "kv").open("rb") as f:
        for a in range(0, n, 8192):
            size = min(n - a, 8192)
            disk = np.fromfile(f, dtype="<u2", count=size * 1024).reshape(
                -1, 2, 2, 4, 256
            )
            for kind, tensor in enumerate((cache.keys, cache.values)):
                for head in range(2):
                    raw(tensor)[0, head, a : a + size] = disk[:, kind, head].reshape(
                        size, 256
                    )
    index = np.fromfile(path_for(root, i, "index"), dtype="<u2", count=n * 128)
    cache.index_keys = mx.array(index.reshape(1, n, 128)).view(mx.bfloat16)
    cache.index_position_ids = mx.arange(n, dtype=mx.int32)[None]
    cache.offset = n
    return cache


def rewind(cache, n):
    # Discard the suffix between requests, including any partial block.
    cache.offset = n
    cache.index_keys = cache.index_keys[:, :n]
    cache.index_position_ids = cache.index_position_ids[..., :n]
    cache.clear_index_blocks()


def reference_prompt(enc, prompt, previous):
    """Tokenize chat delimiters from their literal spellings for this control."""
    if previous is None:
        before = []
        content = enc.encode_ordinary("\n" + prompt)
    else:
        before = [] if previous in STOP else [previous]
        before += enc.encode("<|im_end|>\n<|im_start|>user\n", allowed_special="all")
        content = enc.encode_ordinary(prompt)
    after = enc.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think></think>", allowed_special="all"
    )
    return before + content + after


def continuation(st, root, enc, candidate):
    """Teacher-force every prefix of the emitted response, with full KV and experts.

    Inputs are the question followed by the preceding greedy IDs. An exact
    match at each step establishes equality of the complete greedy path.
    Independent questions share reads but never share a generated suffix.
    """
    n = candidate["prefix"]
    report = read_report(root, n)
    if (
        report["tokens"]["sha256"] != candidate["prefix_sha256"]
        or sha(report_path(root, n).read_bytes()) != candidate["checkpoint_sha256"]
    ):
        raise ValueError("The transcript was not produced on this prefix")
    state = get_recurrent(root, n)
    cases = []
    session = candidate.get("session", False)
    previous = None
    meta = []
    embed = st.embed()
    for case in candidate["results"]:
        steps = case["steps"]
        prompt = case["prompt"]
        first = reference_prompt(enc, prompt, previous) if session else ask(enc, prompt)
        ids = [first] + [[x["token"]] for x in steps[:-1]]
        if session and steps:
            previous = steps[-1]["token"]
            meta.append(sha(np.asarray(first, dtype="<u4")))
        if not steps or any(x["stop"] for x in steps[:-1]):
            raise ValueError("Invalid generation boundaries")
        inputs = [mx.array(z, dtype=mx.int32)[None] for z in ids]
        h = [mx.tile(embed(x), (1, 1, st.c.hc_count)) for x in inputs]
        mx.eval(h)
        cases.append((prompt, inputs, h))
    del embed
    lengths = [sum(x.shape[1] for x in seq) for _, seq, _ in cases]
    room = sum(lengths) if session else max(lengths)
    if n + room > LIMIT:
        raise ValueError("Transcript exceeds native context")
    pools = {}
    for i in range(st.c.num_hidden_layers):
        layer = st.layer(i)
        if i in LAYERS:
            cache = dense_cache(root, i, n, room)
        offset = n
        for case_idx, (_, inputs, h) in enumerate(cases):
            if case_idx == 0 or not session:
                if layer.is_linear:
                    cache = recurrent(i, state)
                elif case_idx:
                    rewind(cache, n)
                offset = n
            for j, x in enumerate(inputs):
                length = x.shape[1]
                mask = None if length == 1 or layer.is_linear else "causal"
                pos = mx.arange(offset, offset + length, dtype=mx.int32)[None]
                y = layer(h[j], x, mask, cache, pos)
                mx.eval(y, cache.state)
                if not layer.is_linear and not j and not case_idx:
                    pooled = digest(cache.index_block_keys[:, :, : n // 4])
                    if pooled != sha_prefix(path_for(root, i, "pool"), n * 64):
                        raise ValueError(f"Pooled keys differ at layer {i}")
                    pools[str(i)] = pooled
                h[j] = y
                offset += length
        del layer, cache
        if i in LAYERS:
            log("full-history control layer", i + 1)
    mix, head = st.mixer(), st.head()
    results = []
    end = n
    for case_idx, (prompt, inputs, hidden) in enumerate(cases):
        steps = []
        if not session:
            end = n
        start = end
        for x, z in zip(inputs, hidden, strict=True):
            end += x.shape[1]
            scores = head(mix(z)[:, -1:])
            steps.append(outputs(z, scores, end))
        result = {"prompt": prompt, "steps": steps}
        if session:
            result.update(
                start=start,
                input_count=inputs[0].shape[1],
                input_sha256=meta[case_idx],
                answer=enc.decode([row["token"] for row in steps if not row["stop"]]),
            )
        results.append(result)
    return {
        "session": session,
        "prefix_sha256": report["tokens"]["sha256"],
        "checkpoint_sha256": candidate["checkpoint_sha256"],
        "pooled_sha256": pools,
        "results": results,
    }


def sha_prefix(path, length):
    from hashlib import sha256

    h = sha256()
    with path.open("rb") as f:
        while length:
            data = f.read(min(length, 8 << 20))
            if not data:
                raise OSError("Short file")
            h.update(data)
            length -= len(data)
    return h.hexdigest()


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int, default=8)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--direct", type=int)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    mx.set_cache_limit(16 << 20)
    start = time.perf_counter()
    args.root.mkdir(exist_ok=True, parents=True)
    enc = encoder(args.model)
    st = Store(args.model, args.root)
    try:
        if args.direct:
            n = args.direct
            data = direct(st, enc, n, args.limit)
        else:
            candidate = json.loads(args.verify.read_bytes())
            n = candidate["prefix"]
            data = continuation(st, args.root, enc, candidate)
        data.update(
            mode="direct" if args.direct else "continuation",
            model=MODEL,
            revision=REVISION,
            prefix=n,
            peak_process_bytes=peak_bytes(),
            seconds=time.perf_counter() - start,
        )
        save_json(args.output, data)
        log("saved", data["mode"], n, len(data["results"]), "prompts")
    finally:
        st.close()


if __name__ == "__main__":
    main()
