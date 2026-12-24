"""Exercise the final 512 causal rows of layer one at the actual 4M file geometry."""

import argparse
import gc
import json
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
from tokenizers import Tokenizer

from check_seek import N
from dense_reference import BLOCK, digest, fingerprint, identity, prepare, raw
from first_layer import dictionary, gather_kv
from native import DEFAULT_MODEL
from packed_archive import HEAD_ROW, segment_path, write_segment
from packed_kv import read_head
from segmented_dense import layer_pass
from staged_dense import decoder, head
from unified_head import UnifiedHead


class FirstLayer:
    def __init__(self, root):
        self.root = root
        self.size = N - BLOCK
        self.packed_read = 0

    def read_head_into(self, i, h, key, buf):
        if i != 0 or len(buf) != self.size * HEAD_ROW:
            raise ValueError("Only the first layer prefix is available")
        with segment_path(self.root, 0, i, h, key).open("rb") as stream:
            self.packed_read += read_head(stream, len(buf), buf)


def prefix_files(path, ids, root):
    model = SimpleNamespace(
        embed_tokens=head(path).embed_tokens, layers=[decoder(path, 0)]
    )
    table, index = dictionary(model, ids, True)
    count = 0
    for h in range(2):
        pair = gather_kv(model, index[:-BLOCK], table, h)
        for i, key in enumerate(("k", "v")):
            view = raw(pair[i])
            item = write_segment(segment_path(root, 0, 0, h, key), view)
            count += item["bytes"]
            del view
        del pair
    return count


def run(args):
    mx.set_cache_limit(8 << 20)
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tape, ids = prepare(tok, N)
    info = identity(args.model, tape, ids)
    reference = json.loads(args.control.read_bytes())
    if (
        reference["identity"] != info
        or reference["mode"] != "full"
        or not reference["aligned"]
    ):
        raise ValueError("Expected matching dense first-layer reference")
    control = next(r for r in reference["rows"] if r["n"] == N)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp)
        start = perf_counter()
        packed = prefix_files(args.model, ids, root)
        setup = perf_counter() - start
        gc.collect()
        mx.clear_cache()
        hidden = head(args.model).embed_tokens(
            mx.array(ids[-BLOCK:], dtype=mx.int32)[None]
        )
        mx.eval(hidden)
        chunks = [hidden]
        store = FirstLayer(root)
        scratch = UnifiedHead(N)
        files, record = layer_pass(
            decoder(args.model, 0), chunks, store, scratch, 0, root, 0
        )
        if record["kv_sha256"] != control["kv_sha256"] or store.packed_read != packed:
            raise ValueError("Prefix or suffix KV mismatch")
        signature = fingerprint(chunks[0])
        if signature != control["outputs"][str(BLOCK)]["hidden"]:
            raise ValueError("Final hidden block differs from the wide control")
        return {
            "identity": info,
            "control_sha256": digest(args.control),
            "layers_tested": 1,
            "verified_ids": len(ids),
            "prefix_packed_bytes": packed,
            "packed_layer_bytes": packed + sum(f["bytes"] for f in files.values()),
            "decoded_layer_bytes": 4 * N * HEAD_ROW,
            "build_prefix_s": setup,
            "last_block": {**record, "hidden": signature, "elements": chunks[0].size},
            "peak_mlx_bytes": mx.get_peak_memory(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or not a.out.parent.is_dir():
        p.error("Choose a fresh output path")
    r = run(a)
    with a.out.open("x") as f:
        json.dump(r, f, indent=2)
        f.write("\n")
    print(r["packed_layer_bytes"], r["last_block"]["seconds"])
