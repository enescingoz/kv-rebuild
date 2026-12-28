"""Single-user streaming with MTP or a verified edit draft."""

import time

import mlx.core as mx

from .corpus import LIMIT, STOP
from .history import LAYERS
from .paired import commit, evaluate_block
from .query import finish
from .reader import SelectedCache
from .rounds import DEMAND, block_acceptance
from .weights import digest


def run(
    net,
    st,
    cc,
    enc,
    prompt,
    limit,
    *,
    inputs,
    emit,
    draft,
    head="split",
    lookup=None,
    journal=None,
):
    if (draft is None) == (lookup is None):
        raise ValueError("Select either MTP or edit proposals")
    if cc[3].offset + len(inputs) + limit - 1 > LIMIT or limit < 1:
        raise ValueError("Insufficient context for this turn")
    steps, visible, rounds = [], [], []
    paged = isinstance(cc[3], SelectedCache)
    started = time.perf_counter()
    proposals, guess = [], None
    while len(steps) < limit:
        tick = time.perf_counter()
        off = cc[3].offset
        before = st.read
        reused = st.reused_bytes
        calls = sum(cc[j].calls for j in LAYERS) if paged else 0
        paired = bool(proposals)
        if paired:
            base_bytes = sum(cc[j].union_bytes for j in LAYERS) if paged else 0
            scores, hidden, traffic = evaluate_block(
                net, cc, steps[-1]["token"], proposals, head=head, journal=journal
            )
        else:
            # Regular prefill, or the last vacant position at the reply limit.
            ids = inputs if not steps else [steps[-1]["token"]]
            x = mx.array([ids], dtype=mx.int32)
            prior = sum(cc[j].bytes for j in LAYERS) if paged else 0
            y = net(
                x,
                cache=cc,
                position_ids=mx.arange(off, off + len(ids), dtype=mx.int32)[None],
                return_hidden=True,
                logits_to_keep=1,
            )
            scores, hidden = y.logits[:, -1:], y.hidden_states[0]
            traffic = [sum(cc[j].bytes for j in LAYERS) - prior] if paged else [0]
        choice = mx.argmax(scores, axis=-1)
        valid = mx.all(mx.isfinite(scores))
        mx.eval(choice, valid)
        if not valid.item():
            raise ArithmeticError("Non-finite target logits")
        target = choice.tolist()[0]
        if len(target) != len(traffic) or (
            paged
            and sum(cc[j].calls for j in LAYERS) - calls != len(LAYERS) * len(target)
        ):
            raise RuntimeError("Incomplete causal verification")
        keep = block_acceptance(target, proposals)
        if paired:
            commit(cc, off, keep, width=len(target))
            if journal is not None:
                journal.keep(keep)
        fetched = st.read - before
        union = fetched + st.reused_bytes - reused
        prefill = not steps
        if not prefill:
            # A joint lookup can share experts. Count all actual reads,
            # including work on rejected suffixes, once per round.
            rounds.append(
                {
                    "proposal": proposals
                    if lookup is not None
                    else (proposals[0] if proposals else None),
                    "kept": keep,
                    "kv_bytes": traffic,
                    "kv_union_bytes": (
                        sum(cc[j].union_bytes for j in LAYERS) - base_bytes
                        if paired and paged
                        else traffic[0]
                    ),
                    "expert_file_bytes": fetched,
                    "expert_union_bytes": union,
                }
            )
        for j in range(keep):
            token = target[j]
            row = hidden[:, j : j + 1] if paired else hidden[:, -1:]
            step = {
                "token": token,
                "stop": token in STOP,
                "offset": cc[3].offset - keep + j + 1,
                "logits_sha256": digest(scores[:, j : j + 1]),
                "hidden_sha256": digest(row),
                "kv_bytes": traffic[j],
                "expert_bytes": union if prefill else DEMAND,
                "forward_seconds": time.perf_counter() - tick if j == 0 else 0.0,
                "elapsed": time.perf_counter() - started,
            }
            if prefill and st.expert_slots:
                step["expert_file_bytes"] = fetched
            steps.append(step)
            if token not in STOP:
                visible.append(token)
                emit(token)
        if token in STOP or len(steps) == limit:
            break
        if limit - len(steps) == 1:
            proposals = []
            continue
        if lookup is not None:
            proposals = lookup.draft(visible, min(7, limit - len(steps) - 1))
            continue
        # Only the draft head uses the turn-local suffix. The target cache
        # retains every prior turn and the entire saved history.
        if prefill:
            draft.reset(net)
            draft.prefill_from_target_hidden(x, hidden, token, None, greedy=True)
        else:
            draft.accept_verified_tokens(
                hidden, guess, keep - 1, target[:keep], None, greedy=True
            )
        guess = draft.draft_block(token, hidden[:, -1:], None, 2, None, greedy=True)
        proposals = [int(guess.item())]
    result = finish(steps, visible, started, enc, prompt, cc, paged)
    result["rounds"] = rounds
    return result
