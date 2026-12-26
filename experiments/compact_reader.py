"""Bounded-context MLX completion over a larger lossless token archive."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen2 import Model, ModelArgs
from tokenizers import Tokenizer

from cone import Tape
from experiment import encode
from kv_rebuild import PageIndex, text_files
from native import DEFAULT_MODEL
from resident_kv import load_qwen

RECENT = 512
EVIDENCE = 160
LIMIT = 1280
WEIGHTS = Path("results/compact/q4.safetensors")


def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    net, _ = load_qwen(DEFAULT_MODEL)
    nn.quantize(net, group_size=64, bits=4)
    mx.eval(net.parameters())
    mx.save_safetensors(str(path), dict(tree_flatten(net.parameters())))


def load(path):
    if not path.is_file():
        raise FileNotFoundError("Run compact_reader.py prepare first")
    args = ModelArgs.from_dict(json.loads((DEFAULT_MODEL / "config.json").read_bytes()))
    net = Model(args).model
    nn.quantize(net, group_size=64, bits=4)
    net.load_weights(str(path))
    net.eval()
    mx.eval(net.parameters())
    return net


def tokenizer():
    return Tokenizer.from_file(str(DEFAULT_MODEL / "tokenizer.json"))


def generate(net, cache, prompt, steps, stop=True):
    tokens = []
    times = []
    for _ in range(steps):
        h = net(mx.array(tokens[-1:] or prompt, mx.int32)[None], cache=cache)
        scores = net.embed_tokens.as_linear(h[:, -1:])
        tokens.append(mx.argmax(scores).item())
        times.append(perf_counter())
        if stop and tokens[-1] == 151643:
            break
    return tokens, times


class Bindings:
    """Follow unique, top-level constant assignments without executing the input."""

    name = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
    assignment = re.compile(
        r"^([A-Z][A-Z0-9_]{2,})[ \t]*=(?!=)[ \t]*(.+)$", re.MULTILINE
    )

    def __init__(self, text):
        self.lines = {}
        for m in self.assignment.finditer(text):
            name = m[1]
            if name in self.lines or len(m[0]) > 512:
                self.lines[name] = None
            else:
                self.lines[name] = (m[0], m[2].strip())

    def lookup(self, question):
        result = []
        for key in dict.fromkeys(self.name.findall(question)):
            seen = set()
            chain = []
            while len(chain) < 4 and key not in seen:
                seen.add(key)
                item = self.lines.get(key)
                if not item:
                    break
                line, rhs = item
                chain.append(line)
                if not self.name.fullmatch(rhs):
                    result.extend(reversed(chain))
                    break
                key = rhs
        return list(dict.fromkeys(result))


class Reader:
    def __init__(self, tape, weights=WEIGHTS):
        self.tok = tokenizer()
        self.tape = tape
        self.ids = tape.read(0, tape.size)
        self.index = PageIndex(self.ids, self.tok, index_lines=True)
        self.bindings = Bindings(
            self.tok.decode(self.ids.tolist(), skip_special_tokens=False)
        )
        self.net = load(weights)

    def evidence(self, q):
        lines = self.bindings.lookup(self.tok.decode(q, skip_special_tokens=False))
        if lines:
            encoded = encode(self.tok, "\n" + "\n".join(lines) + "\n")
            if len(encoded) <= EVIDENCE:
                return encoded
        return self.index.passage(q, EVIDENCE)

    def query(self, q, steps=64, *, stop=True):
        if (
            not q
            or steps < 1
            or min(len(self.ids), RECENT) + EVIDENCE + len(q) + steps - 1 > LIMIT
        ):
            raise ValueError("Empty query or active context budget exceeded")
        start = perf_counter()
        evidence = self.evidence(q)
        prompt = self.ids[-RECENT:].tolist() + evidence + q
        cache = [KVCache() for _ in self.net.layers]
        tokens, times = generate(self.net, cache, prompt, steps, stop)
        return tokens, {
            "first": times[0] - start,
            "total": times[-1] - start,
            "prompt": len(prompt),
            "evidence": len(evidence),
            "positions": cache[0].offset,
            "allocated": sum(c.keys.nbytes + c.values.nbytes for c in cache),
        }

    def ask(self, text, steps=64):
        tokens, _ = self.query(encode(self.tok, text), steps)
        return self.tok.decode(tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    build = commands.add_parser("build")
    build.add_argument("input", type=Path)
    build.add_argument("output", type=Path)
    lookup = commands.add_parser(
        "lookup", help="Print unique constant definitions without generating"
    )
    lookup.add_argument("archive", type=Path)
    lookup.add_argument("name")
    ask = commands.add_parser("ask")
    ask.add_argument("archive", type=Path)
    ask.add_argument("question")
    ask.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    mx.set_cache_limit(32 << 20)
    if args.action == "prepare":
        prepare(WEIGHTS)
    elif args.action == "build":
        ids = encode(tokenizer(), text_files(args.input))
        tape = Tape.build([ids])
        if not np.array_equal(ids, tape.read(0, len(ids))):
            raise ValueError("Token archive did not round-trip")
        if args.output.suffix != ".qbc":
            raise ValueError("Use a private .qbc archive")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as f:
            f.write(tape.data)
        print(f"Verified {len(ids):,} IDs")
    elif args.action == "lookup":
        if not Bindings.name.fullmatch(args.name):
            parser.error("Expected a single uppercase constant name")
        tape = Tape(args.archive.read_bytes())
        text = tokenizer().decode(
            tape.read(0, tape.size).tolist(), skip_special_tokens=False
        )
        lines = Bindings(text).lookup(args.name)
        print("\n".join(lines) if lines else "No unique definition found")
    else:
        reader = Reader(Tape(args.archive.read_bytes()))
        print(reader.ask(args.question, args.steps))


if __name__ == "__main__":
    main()
