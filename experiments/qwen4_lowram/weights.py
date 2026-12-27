"""Stage text components from the pinned, unmodified MLX safetensors shards."""

import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_vlm.models.qwen4_exp import language as lang
from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig
from mlx_vlm.models.qwen4_exp.ple_storage import build_quantized_ple_manifest

REVISION = "1818a053e7a73515b84be7661dd628c4db7e375f"
MODEL = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
CONFIG_HASH = "bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066"
TYPES = {"U32": "<u4", "BF16": "<u2", "I64": "<i8"}


def raw(a):
    return np.asarray(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(raw(a))).hexdigest()


def state_digests(cache):
    values = cache.state if isinstance(cache, lang.QSAKVCache) else cache.cache
    return [digest(a) if isinstance(a, mx.array) else a for a in values]


def empty_cache(i):
    if i % 4 == 3:
        return lang.QSAKVCache()
    return lang.ArraysCache(size=4 if i == 1 else 2)


class Store:
    """Read one component at a time. Preserve per-module quantization settings."""

    def __init__(self, model, work):
        model = Path(model).expanduser().resolve()
        config = (model / "config.json").read_bytes()
        if hashlib.sha256(config).hexdigest() != CONFIG_HASH:
            raise ValueError(f"Expected {MODEL} at {REVISION}")
        self.cfg = json.loads(config)
        self.c = TextConfig.from_dict(self.cfg["text_config"])
        self.ple = Path(work) / "ngram.json"
        build_quantized_ple_manifest(model, self.ple, cache_rows=0)
        self.c.ple_storage = {"manifest": str(self.ple), "cache_rows": 0}
        self.q = self.cfg["quantization"]
        self.data = {}
        self.read = 0
        self.files = {}
        files = sorted(model.glob("model-?????-of-00007.safetensors"))
        if len(files) != 7:
            raise ValueError("All seven model shards are required")
        for file in files:
            length = file.stat().st_size
            with file.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 1 <= n <= 100_000_000:
                    raise ValueError("Malformed safetensors header")
                meta = json.loads(f.read(n))
            for name, spec in meta.items():
                if (
                    not name.startswith(("language_model.", "mtp."))
                    or ".ngram_embedding." in name
                ):
                    continue
                a, b = spec["data_offsets"]
                size = (
                    math.prod(spec["shape"]) * np.dtype(TYPES[spec["dtype"]]).itemsize
                )
                if name in self.data or a < 0 or b - a != size or b + 8 + n > length:
                    raise ValueError(f"Invalid weight entry {name}")
                self.data[name] = (file, a + 8 + n, b - a, spec["shape"], spec["dtype"])
            self.files[file] = file.open("rb", buffering=0)

    def close(self):
        for f in self.files.values():
            f.close()

    def tensor(self, key):
        file, start, size, shape, storage = self.data[key]
        self.read += size
        f = self.files[file]
        f.seek(start)
        a = np.fromfile(f, TYPES[storage], count=math.prod(shape)).reshape(shape)
        v = mx.array(a)
        return v.view(mx.bfloat16) if storage == "BF16" else v

    def component(self, prefix, module, route=None):
        full = "language_model." + prefix
        weights = [
            (name[len(full) + 1 :], name)
            for name in self.data
            if name.startswith(full + ".")
        ]
        bundle = nn.Module()
        bundle.node = module

        def quantize(path, part):
            key = full + path[4:]
            if key + ".scales" not in self.data:
                return False
            q = self.q.get(key, self.q)
            return {t: q[t] for t in ("bits", "group_size", "mode")}

        nn.quantize(bundle, class_predicate=quantize)
        if route is not None:
            switch = module.mlp.switch_mlp
            switch.eval()
            del module.mlp.switch_mlp
            module.mlp.switch_mlp = route(self, full + ".mlp.switch_mlp", switch)
            weights = [
                (k, name) for k, name in weights if not k.startswith("mlp.switch_mlp.")
            ]
        bundle.node.load_weights(
            [(key, self.tensor(name)) for key, name in weights], strict=True
        )
        bundle.node.eval()
        mx.eval(bundle.node.parameters())
        return bundle.node

    def embed(self):
        return self.component(
            "model.embed_tokens", nn.Embedding(self.c.vocab_size, self.c.hidden_size)
        )

    def layer(self, i, route=None):
        return self.component(
            f"model.layers.{i}", lang.Qwen4ExpDecoderLayer(self.c, i), route
        )

    def mixer(self):
        return self.component(
            "model.hyper_connection_mixer",
            lang.Qwen4ExpGatedResidual(self.c, use_combine=False),
        )

    def head(self):
        return self.component(
            "lm_head", nn.Linear(self.c.hidden_size, self.c.vocab_size, bias=False)
        )

    def model(self, layers):
        net = lang.LanguageModel(self.c, ModelConfig.from_dict(self.cfg))
        del net.model.layers
        net.model.layers = layers
        net.model.embed_tokens = self.embed()
        net.model.hyper_connection_mixer = self.mixer()
        net.lm_head = self.head()
        return net
