"""Compare full KV with oMLX's 25% expert cache and the disk-backed reader.

Run each engine in a fresh process on the same saved prompts and prefix. This
exercises the oMLX expert implementation, not its HTTP server or MTP engine.
"""

import argparse
import json
import resource
import time
from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx

from footprint import peak_bytes

from .build import get_recurrent, log, recurrent
from .corpus import ask, encoder
from .history import LAYERS, path_for, read_report, report_path, save_json, sha
from .metrics import DeviceSamples, disk_read_bytes
from .prefill import array_from_file
from .query import add_reader_options, load_network, reader, run
from .reader import selected_attention
from .reference import dense_cache, rewind
from .weights import MODEL, REVISION, Store


class LazySwitch:
    """Keep just the shape and quantization metadata until oMLX binds the shards."""

    def __init__(self, st, name, switch):
        # The offloader sizes slots from the incoming module. A freshly
        # quantized layer has FP32 scales even when the checkpoint is BF16.
        # Bind metadata from every tensor before oMLX plans any allocations.
        for projection in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(switch, projection)
            for field in ("weight", "scales", "biases"):
                _, _, _, shape, dtype = st.data[f"{name}.{projection}.{field}"]
                if tuple(shape) != layer[field].shape:
                    raise ValueError("Expert tensor shape differs from checkpoint")
                target = {"U32": mx.uint32, "BF16": mx.bfloat16}[dtype]
                layer[field] = mx.zeros(tuple(shape), dtype=target)
        self.switch = switch


def vendor_model(st, path):
    from omlx.patches import moe_expert_offload as offload

    layers = [st.layer(i, LazySwitch) for i in range(40)]
    for layer in layers:
        layer.mlp.switch_mlp = layer.mlp.switch_mlp.switch
    network = st.model(layers)
    # The checkpoint's text weights are under "language_model".
    wrapped = {"language_model": network}
    count = offload.apply_moe_expert_offload(wrapped, path, resident_fraction=0.25)
    if count != 40 or offload.materialize_offload_state(wrapped) != 40:
        raise RuntimeError("Did not activate all 40 original expert caches")
    experts = offload.moe_offload_caches(wrapped)
    if any(c.capacity != 64 or c.n_experts != 256 for c in experts):
        raise RuntimeError("Expected 64 of 256 expert slots per layer")
    for c in experts:
        for group in c.resident.values():
            if tuple(t.dtype for t in group) != (mx.uint32, mx.bfloat16, mx.bfloat16):
                raise ValueError("Expert cache precision changed")
        if (
            sum(t.nbytes for group in c.resident.values() for t in group)
            != c.capacity * c.expert_bytes
        ):
            raise ValueError("Expert cache width differs from checkpoint")
    network.eval()
    return network, lambda: sum(c.fetched_bytes for c in experts)


class Resident:
    """Prepare ordinary QSAKVCache objects once. Reset suffixes between questions."""

    def __init__(self, root, n, room):
        self.n = n
        self.snapshot = get_recurrent(root, n)
        self.caches = {}
        for i in LAYERS:
            cc = dense_cache(root, i, n, room)
            cc.index_block_keys = array_from_file(
                path_for(root, i, "pool"), (1, 1, n // 4, 128)
            )
            cc.index_block_ratio = 4
            mx.eval(cc.state)
            self.caches[i] = cc

    def new(self):
        for cc in self.caches.values():
            if cc.offset != self.n:
                blocks = cc.index_block_keys[:, :, : self.n // 4]
                rewind(cc, self.n)
                cc.index_block_ratio = 4
                cc.index_block_keys = blocks
                mx.eval(cc.state)
        return [
            self.caches[i] if i in LAYERS else recurrent(i, self.snapshot)
            for i in range(40)
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--engine", choices=["omlx", "full", "rebuild"], required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    add_reader_options(p)
    args = p.parse_args()
    if args.engine != "rebuild" and (args.index != "native" or args.expert_slots):
        p.error("The resident controls use the stock index")
    if not 1 <= args.rounds <= 10 or args.output.resolve() == args.prompts.resolve():
        p.error("Use 1 to 10 passes and a separate output file")
    original = json.loads(args.prompts.read_bytes())
    n = original["prefix"]
    if (
        original["model"] != MODEL
        or original["revision"] != REVISION
        or sha(report_path(args.root, n).read_bytes()) != original["checkpoint_sha256"]
        or read_report(args.root, n)["tokens"]["sha256"] != original["prefix_sha256"]
    ):
        p.error("Wrong source checkpoint")
    prompts = [x["prompt"] for x in original["results"]]
    t0 = time.perf_counter()
    mx.set_cache_limit(16 << 20)
    enc = encoder(args.model)
    resident = args.engine != "rebuild"
    if resident:
        if args.engine == "omlx":
            if args.workers:
                p.error("The oMLX control uses its own expert reader")
            st = Store(args.model, args.root)
            net, meter = vendor_model(st, args.model)
            log("oMLX experts staged")
        else:
            st, net = load_network(args.model, args.root, args.workers)

            def meter():
                return st.read

        room = max(len(ask(enc, x)) for x in prompts) + original["limit"]
        source = Resident(args.root, n, room)
    else:
        st, net, source = reader(
            args.model,
            args.root,
            n,
            args.workers,
            index=args.index,
            expert_slots=args.expert_slots,
        )
        meter = None
    rounds = []
    output = {
        "engine": args.engine,
        "workers": args.workers,
        "index": args.index,
        "expert_slots": args.expert_slots,
        "expert_format": ["U32", "BF16", "BF16"],
        "prefix": n,
        "checkpoint_sha256": original["checkpoint_sha256"],
        "prompts_sha256": sha(args.prompts.read_bytes()),
        "setup_seconds": time.perf_counter() - t0,
        "rounds": rounds,
    }
    log("ready", round(output["setup_seconds"], 3))
    try:
        with nullcontext() if resident else selected_attention():
            for r in range(args.rounds):
                results = []
                start = disk_read_bytes()
                with DeviceSamples() as gpu:
                    for prompt in prompts:
                        cc = source.new()
                        result = run(
                            net,
                            st,
                            cc,
                            enc,
                            prompt,
                            original["limit"],
                            resident_meter=meter,
                        )
                        del cc
                        results.append(result)
                        log(r + 1, repr(result["answer"]), round(result["seconds"], 3))
                rounds.append(
                    {
                        "disk_read_bytes": disk_read_bytes() - start,
                        "device_busy_percent": gpu.busy,
                        "device_interval_seconds": gpu.interval,
                        "unavailable_samples": gpu.failed,
                        "results": results,
                    }
                )
                output.update(
                    peak_process_bytes=peak_bytes(),
                    peak_mlx_bytes=mx.get_peak_memory(),
                    peak_resident_bytes=resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                )
                save_json(args.output, output)
    finally:
        st.close()


if __name__ == "__main__":
    main()
