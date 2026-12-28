"""Verify up to seven Qwen4 proposals and the preceding real token in a single pass.

The quantized head in this checkpoint does not qualify for automatic
batch-invariant decode. Use the runtime's row-invariant projections on the
body, the paged expert reader, and checked six-bit vocabulary projections.
Only the target model can emit a token. Never apply these rules to prefill.
"""

import mlx.core as mx

from .decode_index import project_row, ranked
from .head import paired_logits
from .history import LAYERS
from .reader import SelectedCache
from .weights import lang


def native_head(store, target):
    """Use the optional next-token head from these exact seven shards."""
    from mlx import nn
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import (
        Qwen4ExpMTPConfig,
        Qwen4ExpMTPDraftModel,
    )

    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig.from_dict(store.cfg))
    keys = [k for k in store.data if k.startswith("mtp.")]
    if len(keys) != 76 or sum(store.data[k][2] for k in keys) != 510_062_208:
        raise ValueError("Expected the original Qwen4 MTP tensors")
    weights = head.sanitize({k: store.tensor(k) for k in keys})

    def quantization(path, part):
        if path + ".scales" not in weights:
            return False
        spec = store.q.get("mtp." + path, store.q)
        return {name: spec[name] for name in ("bits", "group_size", "mode")}

    nn.quantize(head, class_predicate=quantization)
    head.load_weights(list(weights.items()), strict=True)
    head.eval()
    mx.eval(head.parameters())

    # The bundled predicate checks the experimental model_type spelling.
    # This pinned release calls the same text implementation qwen4_moe_text.
    def layout(config):
        return config.model_type, config.hidden_size, config.hc_count, config.vocab_size

    expected = ("qwen4_moe_text", 2048, 4, 248320)
    if (
        not isinstance(target, lang.LanguageModel)
        or layout(target.args) != expected
        or layout(head.args) != expected
    ):
        raise ValueError("Incompatible Qwen4 text model and draft head")
    head.reset(target)
    return head


def _attention(vf, layer, x, cache, positions, traffic):
    """Verify consecutive queries with separate masks over one shared KV panel."""
    if (
        not isinstance(cache, SelectedCache)
        or not cache.compact
        or cache.history.io is None
    ):
        raise ValueError("Paired decode requires the compact parallel reader")
    start = cache.offset
    rows = x.shape[1]
    indexer = layer.indexer
    projected = vf._linear(indexer.index_qk_proj, x)
    queries = []
    # Project each query separately, then share one pass over the pooled keys.
    # ranked() hides newly completed blocks from all earlier positions.
    try:
        for j in range(rows):
            cache.offset = start + j
            query = project_row(
                indexer, projected[:, j : j + 1], cache, positions[:, j : j + 1]
            )
            queries.append(query)
    finally:
        cache.offset = start
    selected = ranked(mx.concatenate(queries, axis=2), cache.index_block_keys, start)
    q, k, v = vf._linears((layer.q_proj, layer.k_proj, layer.v_proj), x)
    q, k, v, gate, mask = layer._prepare_projected_qkv(
        q, k, v, cache, positions, None, None
    )
    if mask is not None or cache.offset != start + rows:
        raise ValueError("Unexpected joint QSA layout")
    output = cache.attend_joint(q, k, v, selected, layer.scale, traffic)
    output = output.transpose(0, 2, 1, 3).reshape(1, rows, -1)
    return vf._linear(layer.o_proj, output * mx.sigmoid(gate))


def _experts(vf, layer, x):
    """Preserve native routing and combine all expert fetches."""
    if layer.top_k != 8 or not layer.norm_topk_prob:
        raise ValueError("Expected normalized top-eight routing")
    gates = mx.softmax(vf._linear(layer.gate, x), axis=-1, precise=True)
    indices = mx.argpartition(gates, kth=-8, axis=-1)[..., -8:]
    # Dispatch the route calculation before constructing the shared branch.
    # switch_mlp still waits on these IDs before reusing the previous panel.
    if x.shape[1] > 2:
        mx.async_eval(indices)
    scores = mx.take_along_axis(gates, indices, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    routed = layer.switch_mlp(x, indices)
    shared = vf._feed_forward(layer.shared_expert, x)
    # This scalar projection has a shape-sensitive reduction. At layer 32
    # a single differing gate value changed 623 hidden entries on the
    # coding control. Keep shared expert scales in decode order.
    scale = mx.concatenate(
        [layer._shared_expert_scale(x[:, j : j + 1]) for j in range(x.shape[1])], axis=1
    )
    return (routed * scores[..., None]).sum(axis=-2) + scale * shared


def _hyper(vf, module, h):
    # A single differing injection gate at layer 15 changed 237 residual
    # elements in the 4096-position edit probe. Keep large projections paired.
    activate, mix_streams, injection_gate = lang._qwen4_hyper_pointwise(
        module.hc_count, module.hidden_size
    )
    normed = module.hc_norm(h)
    mix = activate(vf._linear(module.input_mix_weight_down, normed))
    mixed = mix_streams(vf._linear(module.input_mix_weight_up, mix), normed)
    projection = mx.concatenate(
        [module.block_inject_weight(normed[:, j : j + 1]) for j in range(h.shape[1])],
        axis=1,
    )
    return mixed, h, injection_gate(projection)


def _inject(branch, skip, gate):
    return skip + (branch[..., None, :] * gate[..., None]).reshape(*skip.shape)


def evaluate(net, cache, previous, proposal, *, head="split"):
    """Verify a single MTP proposal using the two-position path."""
    return evaluate_block(net, cache, previous, [proposal], head=head)


def evaluate_block(net, cache, previous, proposals, *, head="dual", journal=None):
    """Keep each intermediate restart point until the target accepts a prefix."""
    width = 1 + len(proposals)
    if width not in range(2, 9):
        raise ValueError("Expected one to seven speculative tokens")
    vf = lang._QWEN4_BATCH_INVARIANT_FORWARD
    start = cache[3].offset
    inputs = mx.array([[previous, *proposals]], dtype=mx.int32)
    positions = mx.arange(start, start + width, dtype=mx.int32)[None]
    model = net.model
    h = mx.tile(model.embed_tokens(inputs), (1, 1, net.args.hc_count))
    traffic = [0] * width
    for i, (layer, c) in enumerate(zip(model.layers, cache, strict=True)):
        if layer.is_linear:
            c.start_speculation(width)
        if "ple" in layer:
            h = h + vf._ple(layer.ple, h, inputs, c, None)
        mixed, skip, gate = _hyper(vf, layer.attn_hyper_connection, h)
        if layer.is_linear:
            if journal is not None:
                journal.note(i, mixed)
            branch = vf._gated_delta(layer.linear_attn, mixed, None, c)
        elif not isinstance(c, SelectedCache):
            if start + width < 2052:
                # A native singleton only appends raw index keys here. A
                # batched indexer would eagerly pool additional blocks and
                # leave different state even when every logit matches.
                attention = layer.self_attn
                qk = vf._linear(attention.indexer.index_qk_proj, mixed)
                if qk.shape != (1, width, 640):
                    raise ValueError("Unexpected Qwen4 index projection")
                c.update_indexer(qk[..., 512:], positions)
                branch = vf._attention(attention, mixed, "causal", c, positions, None)
            else:
                if start + 1 < 2052:
                    # Rolling back across the first sparse row also rolls
                    # back the transition from a lazy to a complete pool.
                    c._prior_pool = c.index_block_keys, c.index_block_ratio
                # Keep the resident sparse selection and reduction identical
                # to one-token decoding, including at the 513th group.
                branch = mx.concatenate(
                    [
                        layer.self_attn(
                            mixed[:, j : j + 1],
                            mask=None,
                            cache=c,
                            position_ids=positions[:, j : j + 1],
                        )
                        for j in range(width)
                    ],
                    axis=1,
                )
        else:
            branch = _attention(vf, layer.self_attn, mixed, c, positions, traffic)
        h = _inject(branch, skip, gate)
        mixed, skip, gate = _hyper(vf, layer.mlp_hyper_connection, h)
        h = _inject(_experts(vf, layer.mlp, mixed), skip, gate)
    # The final mixer is shape-sensitive as well. Preserve its per-row
    # arithmetic and share only the six-bit vocabulary read.
    mixed = [model.hyper_connection_mixer(h[:, j : j + 1]) for j in range(width)]
    if head == "split":
        logits = mx.concatenate([net.lm_head(row) for row in mixed], axis=1)
    elif head in {"dual", "audit"}:
        parts = []
        j = 0
        while j < width:
            size = 4 if width - j >= 4 else min(2, width - j)
            parts.append(
                net.lm_head(mixed[j])
                if size == 1
                else paired_logits(
                    net.lm_head, mx.concatenate(mixed[j : j + size], axis=1)
                )
            )
            j += size
        logits = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        if head == "audit":
            split = mx.concatenate([net.lm_head(row) for row in mixed], axis=1)
            if not mx.array_equal(logits.view(mx.uint16), split.view(mx.uint16)).item():
                raise ArithmeticError(
                    f"Vocabulary projection differs after {start} tokens"
                )
    else:
        raise ValueError("Unknown MTP output projection")
    return logits, h, traffic


def commit(cache, start, keep, *, width=2):
    """Commit only the inputs verified by the target and discard the rest."""
    if (
        width not in range(2, 9)
        or not 1 <= keep <= width
        or any(cache[i].offset != start + width for i in LAYERS)
    ):
        raise ValueError("Invalid paired target state")
    for i, c in enumerate(cache):
        if i not in LAYERS:
            c.commit_speculation(keep)
        elif not isinstance(c, SelectedCache):
            if keep < width:
                # Native trim drops even the unchanged pooled index. Keep
                # complete accepted groups for a possible disk spill.
                pool, ratio = c.index_block_keys, c.index_block_ratio
                c.trim(width - keep)
                if pool is not None:
                    c.index_block_keys = pool[:, :, : c.offset // 4]
                    c.index_block_ratio = ratio
            if hasattr(c, "_prior_pool"):
                if start + keep < 2052:
                    c.index_block_keys, c.index_block_ratio = c._prior_pool
                del c._prior_pool
        elif keep < width:
            end = start + keep
            length = end - c.base
            c.keys = c.keys[:, :, :length]
            c.values = c.values[:, :, :length]
            c.index_keys = c.index_keys[:, :length]
            c.index_block_keys = c.index_block_keys[:, :, : end // 4]
            c.offset = end
