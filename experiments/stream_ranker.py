"""Bound resident memory while sharing the GPU between the ranker and Qwen."""

from mlx import core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen3 import TransformerBlock

from ranked_roles import TopicRanker


class _Streamed:
    """Keep the embeddings and first layers. Read the remaining BF16 layers as used."""

    def __init__(self, net, path, resident):
        self.path = path / "model.safetensors"
        self.args = net.args
        self.embed_tokens = net.embed_tokens
        self.norm = net.norm
        self.retained = net.layers[:resident]
        self.depth = len(net.layers)

    def __call__(self, ids):
        x = self.embed_tokens(ids)
        mask = create_attention_mask(x)
        for layer in self.retained:
            x = layer(x, mask)
            mx.eval(x)
        weights = mx.load(str(self.path))
        for i in range(len(self.retained), self.depth):
            layer = TransformerBlock(self.args)
            prefix = f"model.layers.{i}."
            items = [
                (k[len(prefix) :], weights.pop(k))
                for k in list(weights)
                if k.startswith(prefix)
            ]
            layer.load_weights(items, strict=True)
            layer.eval()
            x = layer(x, mask)
            mx.eval(x)
            del layer, items
        return self.norm(x)


class StreamRanker(TopicRanker):
    """Construct this *before* loading the generator to keep the startup peak low."""

    def __init__(self, path, resident=8):
        super().__init__(path)
        if (
            not 0 <= resident < len(self.net.layers)
            or self.net.args.model_type != "qwen3"
        ):
            raise ValueError("Expected a Qwen3 ranker and a valid number of layers")
        self.net = _Streamed(self.net, path, resident)
        mx.clear_cache()
