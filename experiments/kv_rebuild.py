"""Disk-backed Qwen sessions. Each question starts from the immutable input."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from cone import Tape
from dense_archive import DenseArchive, ForkLayer, cache_file, prefill
from dense_reference import CONTEXT
from dense_session import describe
from experiment import encode
from native import DEFAULT_MODEL, LAYERS, load_model

MODES = ("exact", "resident", "stock", "q8", "q4", "adaptive", "grounded", "verified")


def text_files(path):
    path = Path(path)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = [
        p
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and not p.is_symlink()
        and p.suffix.lower() in {".md", ".py", ".txt", ".js", ".ts", ".rs", ".go"}
        and not any(
            part.startswith(".") or part in {"node_modules", "venv", "build", "dist"}
            for part in p.relative_to(path).parts
        )
    ]
    if not files:
        raise ValueError("No supported source files")
    return "".join(
        f"\n# {p.relative_to(path)}\n{p.read_text(encoding='utf-8')}\n" for p in files
    )


class Session:
    """Single-user immutable prefix. Use one session per concurrent reader."""

    def __init__(self, model=DEFAULT_MODEL, mode="exact"):
        if mode not in MODES:
            raise ValueError(mode)
        self.path = Path(model).expanduser()
        self.mode = mode
        if mode == "resident":
            from resident_kv import load_qwen

            self.net, self.tok = load_qwen(self.path)
        else:
            self.net, self.tok = load_model(self.path)
        self.archive = self.cache = None

    def ingest(self, path):
        self.ingest_ids(encode(self.tok, text_files(path)))
        return self

    def ingest_ids(self, ids):
        if not 0 < len(ids) < CONTEXT:
            raise ValueError("Need 1 to 131071 tokens, with room for a question")
        self.archive = self.cache = None
        self.tape = Tape.build([ids])
        self.ids = self.tape.read(0, len(ids))
        if not np.array_equal(ids, self.ids):
            raise ValueError("Tape round trip failed")

    def save_session(self, directory):
        root = Path(directory)
        root.parent.mkdir(parents=True, exist_ok=True)
        info = describe(self.path, self.tape)
        prefill(self.net, self.ids, root, info, progress=False)
        (root / "input.qbc").write_bytes(self.tape.data)
        if self.mode == "resident":
            from resident_kv import build

            build(root)
        return self.open(root)

    def open(self, directory):
        root = Path(directory)
        tape = Tape((root / "input.qbc").read_bytes())
        archive = DenseArchive(root, describe(self.path, tape))
        self.cache = None
        self.tape, self.archive = tape, archive
        self.ids = tape.read(0, tape.size)
        if self.mode == "resident":
            from resident_kv import resident

            self.cache = resident(archive)
        if self.mode in ("stock", "q8", "q4"):
            self.cache = []
            for layer in range(LAYERS):
                c = KVCache()
                c.keys, c.values = archive.load(layer, archive.size)
                c.offset = archive.size
                if self.mode != "stock":
                    c = c.to_quantized(bits=int(self.mode[1:]), group_size=64)
                mx.eval(c.keys, c.values)
                self.cache.append(c)
        if self.mode in ("adaptive", "grounded", "verified"):
            self.index = PageIndex(
                self.ids, self.tok, index_lines=self.mode == "grounded"
            )
        return self

    def start(self, query, steps):
        if self.archive is None:
            raise ValueError("Save or open a session first")
        n = self.archive.size
        if not query or steps < 1 or n + len(query) + steps - 1 > CONTEXT:
            raise ValueError("Empty query or context limit exceeded")
        if self.mode == "resident":
            for c in self.cache:
                c.reset()
            return self.cache
        if self.cache is not None:
            for c in self.cache:
                c.trim(c.offset - n)
            return self.cache
        if self.mode in ("adaptive", "grounded"):
            return self.index.load(self.archive, query)
        return [ForkLayer(self.archive, i, n) for i in range(LAYERS)]

    def forward(self, cache, ids):
        x = mx.array(ids, dtype=mx.int32)[None]
        if self.mode == "resident":
            from resident_kv import forward

            return forward(self.net, cache, x)
        if self.mode in ("exact", "verified"):
            h = self.net.embed_tokens(x)
            for layer, c in zip(self.net.layers, cache, strict=True):
                h = layer(h, mask="causal" if len(ids) > 1 else None, cache=c)
                mx.eval(h, c.tail)
            h = self.net.norm(h)
        else:
            h = self.net(x, cache=cache)
        return self.net.embed_tokens.as_linear(h[:, -1:, :])

    def prepare(self, query, steps):
        cache = self.start(query, steps)
        if self.mode == "grounded":
            room = CONTEXT - len(self.ids) - len(query) - steps + 1
            evidence = self.index.passage(query, room)
            query = evidence + list(query)
        return cache, query

    def generate(self, query, steps, stop=True):
        """Greedy decode. Include query preparation in time to first token."""
        start = perf_counter()
        if self.archive is None:
            raise ValueError("Save or open a session first")
        before = self.archive.bytes_read
        cache, query = self.prepare(query, steps)
        if self.mode == "verified":
            return self.verify(cache, query, steps, stop, start, before)
        times = []
        output = []
        for i in range(steps):
            logits = self.forward(cache, query if i == 0 else output[-1:])
            token = mx.argmax(logits).item()
            times.append(perf_counter() - start)
            output.append(token)
            if stop and token == 151643:
                break
        return output, times, self.archive.bytes_read - before

    def verify(self, cache, query, steps, stop, start, before):
        """Verify up to four copy proposals with one disk scan per round.

        Run each position with the same shapes as serial BF16 decoding. At
        the first miss, discard the tentative tail and emit the correction.
        """
        from dense_batch import LayerView
        from dense_draft import rollback

        view = LayerView(self.archive, len(self.ids))
        for c in cache:
            c.archive = view
        output, times = [], []
        while len(output) < steps:
            draft = self.index.propose(query + output, min(4, steps - len(output) - 1))
            inputs = [output[-1:] if output else query] + [[x] for x in draft]
            states = [
                self.net.embed_tokens(mx.array(x, dtype=mx.int32)[None]) for x in inputs
            ]
            for i, (layer, c) in enumerate(zip(self.net.layers, cache, strict=True)):
                view.select(i)
                for j, x in enumerate(inputs):
                    states[j] = layer(
                        states[j], mask="causal" if len(x) > 1 else None, cache=c
                    )
                    mx.eval(states[j], c.tail)
                view.clear()
            picks = [
                mx.argmax(self.net.embed_tokens.as_linear(self.net.norm(h)[:, -1:]))
                for h in states
            ]
            mx.eval(picks)
            for j, pick in enumerate(picks):
                token = pick.item()
                output.append(token)
                times.append(perf_counter() - start)
                if stop and token == 151643:
                    return output, times, self.archive.bytes_read - before
                if j < len(draft) and draft[j] != token:
                    rollback(cache, len(query) + len(output) - 1)
                    break
        return output, times, self.archive.bytes_read - before

    def evidence(self, key, field=None):
        """Find whole literal terms together on one source line."""
        if not key or self.archive is None or field == "":
            raise ValueError("Expected a nonempty key, optional field and open session")
        patterns = [
            re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
            for term in (key, field)
            if term is not None
        ]
        text = self.tok.decode(self.ids.tolist(), skip_special_tokens=False)
        return [
            line for line in text.splitlines() if all(p.search(line) for p in patterns)
        ]

    def contains(self, key):
        return bool(self.evidence(key))

    def ask(self, question, max_tokens=64, *, require=None, field=None):
        """Optionally abstain unless caller-supplied literals occur together."""
        if field is not None and require is None:
            raise ValueError("A field check requires an identifier")
        if require is not None and not self.evidence(require, field):
            return None
        out, _, _ = self.generate(encode(self.tok, question), max_tokens)
        return self.tok.decode(out)


def load(model=DEFAULT_MODEL, mode="exact"):
    return Session(model, mode)


PAGE = 512
BUDGET = 16


class PagedCache:
    """Keep original RoPE positions, even when intermediate pages are absent."""

    def __init__(self, pair, offset):
        self.offset = offset
        self.local = KVCache()
        self.local.keys, self.local.values = pair
        self.local.offset = self.local.keys.shape[2]

    def update_and_fetch(self, k, v):
        self.offset += k.shape[2]
        return self.local.update_and_fetch(k, v)


class PageIndex:
    """Inverted position list. Rank pages by matching rare token sequences."""

    identifier = re.compile(r"\b[A-Za-z]+-?\d{3,}\b")

    def __init__(self, ids, tok, *, index_lines=False):
        self.ids = ids
        self.tok = tok
        self.npages = (len(ids) + PAGE - 1) // PAGE
        order = np.argsort(ids, kind="stable").astype(np.int32)
        terms, starts = np.unique(ids[order], return_index=True)
        self.hits = dict(zip(terms.tolist(), np.split(order, starts[1:]), strict=True))

        self.lines = {}
        if index_lines:
            text = tok.decode(ids.tolist(), skip_special_tokens=False)
            for line in text.splitlines():
                for key in set(self.identifier.findall(line)):
                    self.lines.setdefault(key, []).append(line)

    def match_lines(self, query, width):
        """Rank identifier groups by additional query words shared with their lines."""
        if not self.lines:
            return []
        text = self.tok.decode(list(query), skip_special_tokens=False)
        keys = set(self.identifier.findall(text))
        # Single intact keys already have a contiguous token neighborhood.
        if len(keys) < 2 and all(key in self.lines for key in keys):
            return []
        candidates = []
        terms = set(re.findall(r"\w+", text.lower()))
        for key in sorted(keys):
            # Hyphen removal is a retrieval hint only. Never loosen contains().
            lookup = key if key in self.lines else key.replace("-", "")
            if lookup not in self.lines:
                continue
            lines = self.lines[lookup]
            if len(lines) > 8:
                continue
            snippet = "\n" + "\n".join(lines)
            words = set(re.findall(r"\w+", snippet.lower()))
            candidates.append((len(terms & words), snippet))
        if not candidates:
            return []
        best = max(score for score, _ in candidates)
        selected = "".join(line for score, line in candidates if score == best)
        ids = encode(self.tok, selected)
        return ids if len(ids) <= width else []

    def passage(self, query, room):
        if room >= 32:
            snippet = self.match_lines(query, min(room, 160))
            if snippet:
                return snippet
        # Reread the neighborhood with the strongest rare n-gram overlap.
        # Prefer recent evidence in a tie. An unmatched query gets no extra text.
        if room < 32:
            return []
        best = (0, 0)
        for j, x in enumerate(query):
            at = self.hits.get(x)
            if at is None or len(at) > 256:
                continue
            for w in range(2, min(9, len(query) - j) + 1):
                at = at[at + w <= len(self.ids)]
                at = at[self.ids[at + w - 1] == query[j + w - 1]]
                if not len(at):
                    break
                if len(at) <= 8:
                    best = max(best, (w / len(at) ** 0.25, int(at[-1])))
        # Two-token coincidences can hijack unrelated code continuations.
        if best[0] < 4:
            return []
        # Complete lines reduce noise when a token match straddles source code.
        # Read from the tape, without regenerating or retokenizing its contents.
        width = min(160, room)
        start = max(0, min(best[1] - width // 2, len(self.ids) - width))
        end = min(start + width, len(self.ids))

        def newline(i):
            return "Ċ" in (self.tok.id_to_token(int(self.ids[i])) or "")

        center = best[1]
        a = next((i for i in range(center - 1, start - 1, -1) if newline(i)), start)
        b = next((i for i in range(center, end) if newline(i)), end)
        # Keep adjacent lines with the same identifier.
        left = next((i for i in range(a - 1, start - 1, -1) if newline(i)), start)
        right = next((i for i in range(b + 1, end) if newline(i)), end)
        if self.ids[center] in self.ids[left:a]:
            a = left
        if self.ids[center] in self.ids[b:right]:
            b = right
        return self.ids[a:b].tolist()

    def rank(self, query):
        q = np.asarray(query, dtype=np.uint32)
        scores = np.zeros(self.npages)
        for j, x in enumerate(query):
            at = self.hits.get(x)
            if at is None or len(at) > 1024:
                continue
            # Exact n-grams across page boundaries. Never use a label or a gold offset.
            for width in range(1, min(6, len(q) - j) + 1):
                if width > 1:
                    at = at[at + width <= len(self.ids)]
                    at = at[self.ids[at + width - 1] == q[j + width - 1]]
                if not len(at):
                    break
                scores[np.unique(at // PAGE)] += 4.0**width / len(at)
        return np.argsort(-scores, kind="stable")

    def select(self, query):
        pages = {0, *range(max(0, self.npages - 4), self.npages)}
        for page in self.rank(query):
            for x in (page, page - 1, page + 1):
                if len(pages) < BUDGET and 0 <= x < self.npages:
                    pages.add(int(x))
            if len(pages) >= BUDGET:
                break
        return sorted(pages)

    def load(self, archive, query):
        pages = self.select(query)
        spans = []
        for page in pages:
            lo = page * PAGE
            hi = min(lo + PAGE, archive.size)
            if spans and lo == spans[-1][1]:
                lo = spans.pop()[0]
            spans.append((lo, hi))
        rows = sum(b - a for a, b in spans)

        def read(i):
            array = np.empty((1, 2, rows, 128), dtype="<u2")
            with cache_file(archive.root, i // 2, "kv"[i % 2]).open(
                "rb", buffering=0
            ) as f:
                for h in range(2):
                    cursor = 0
                    for a, b in spans:
                        f.seek((h * archive.size + a) * 256)
                        part = array[0, h, cursor : cursor + b - a]
                        if f.readinto(part) != part.nbytes:
                            raise ValueError("Truncated KV page")
                        cursor += b - a
            return array

        caches = []
        with ThreadPoolExecutor(4) as pool:
            data = pool.map(read, range(2 * LAYERS))
            for _ in range(LAYERS):
                pair = [mx.array(next(data)).view(mx.bfloat16) for _ in range(2)]
                mx.eval(pair)
                caches.append(PagedCache(pair, archive.size))
        archive.bytes_read += rows * LAYERS * 1024
        return caches

    def propose(self, tail, count):
        if count < 1:
            return []
        positions = self.hits.get(tail[-1])
        if positions is None:
            return []
        positions = positions[positions + count < len(self.ids)]
        best = None
        for width in range(2, min(len(tail), 12) + 1):
            positions = positions[positions >= width - 1]
            positions = positions[self.ids[positions - width + 1] == tail[-width]]
            if not len(positions):
                break
            if width >= 3:
                best = int(positions[-1]) + 1
        return [] if best is None else self.ids[best : best + count].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser(
        "build", help="Create a private dense session from text or a source tree"
    )
    create.add_argument("path", type=Path)
    create.add_argument("session", type=Path)
    pack = commands.add_parser(
        "pack", help="Prepare a lossless Metal cache for resident mode"
    )
    pack.add_argument("session", type=Path)
    ask = commands.add_parser("ask", help="One independent greedy continuation")
    ask.add_argument("session", type=Path)
    ask.add_argument("prompt")
    ask.add_argument("--mode", choices=MODES, default="exact")
    ask.add_argument("--steps", type=int, default=64)
    ask.add_argument(
        "--require",
        help="Return no answer unless this whole identifier occurs in the tape",
    )
    ask.add_argument(
        "--field", help="Require this literal on the same line as --require"
    )
    bench = commands.add_parser(
        "benchmark", help="Paired stock, sparse and evidence-assisted trials"
    )
    bench.add_argument("--context", type=int, choices=[65536, 130560], default=65536)
    bench.add_argument("--directory", type=Path, default=Path("results/kv-rebuild"))
    bench.add_argument("--steps", type=int, default=256)
    bench.add_argument("--seed", type=int, default=265130)
    bench.add_argument("--modes", choices=MODES, nargs="+", default=["grounded"])
    bench.add_argument(
        "--ladder",
        action="store_true",
        help="Check grounded mode at 65K before advancing to 130K",
    )
    bench.add_argument(
        "--stress",
        action="store_true",
        help="Also test two-record prompts and reformatted identifiers",
    )
    args = parser.parse_args()
    mx.set_cache_limit(16 << 20)
    if args.action == "pack":
        from resident_kv import build

        print(f"Prepared {build(args.session):,} bytes")
    elif args.action == "benchmark":
        from kv_benchmark import benchmark, ladder

        if args.ladder:
            ladder(args)
        else:
            benchmark(args)
    elif args.action == "build":
        s = load().ingest(args.path).save_session(args.session)
        print(f"Verified {s.tape.size:,} tokens")
    else:
        if args.mode == "resident":
            mx.set_cache_limit(145 << 20)
        answer = (
            load(mode=args.mode)
            .open(args.session)
            .ask(args.prompt, args.steps, require=args.require, field=args.field)
        )
        print("Required evidence absent" if answer is None else answer)


if __name__ == "__main__":
    main()
