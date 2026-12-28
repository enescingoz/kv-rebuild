"""Accounting and acceptance rules shared by the live verifier and offline checks."""

from .corpus import STOP
from .history import BLOCK_BYTES, LAYERS

ROW = 1_769_472
DEMAND = 40 * 8 * ROW
MAX_KV = len(LAYERS) * 512 * BLOCK_BYTES


def accepted(token, proposal):
    """The second row is usable only when its assumed input was correct."""
    return 2 if proposal == token and token not in STOP else 1


def verify_rounds(result, limit, slots, *, joint=False):
    steps = result["steps"]
    cursor = 1  # The first prediction is ordinary question prefill.
    for r in result["rounds"]:
        proposal = r["proposal"]
        if cursor >= len(steps):
            raise ValueError("Extra verification round")
        if proposal is None:
            if cursor + 1 != limit:
                raise ValueError("Unexpected singleton round")
            width = 1
        elif type(proposal) is int and 0 <= proposal < 248320 and cursor + 1 < limit:
            width = 2
        else:
            raise ValueError("Invalid MTP proposal")
        count = accepted(steps[cursor]["token"], proposal)
        if count != r["kept"] or cursor + count > len(steps):
            raise ValueError("An unverified row escaped")
        kv = r["kv_bytes"]
        if len(kv) != width or not all(
            type(n) is int and 0 < n <= MAX_KV and n % BLOCK_BYTES == 0 for n in kv
        ):
            raise ValueError("Invalid verification KV reads")
        if ("kv_union_bytes" in r) != joint:
            raise ValueError("Missing or unexpected KV union")
        if joint:
            union = r["kv_union_bytes"]
            if (
                type(union) is not int
                or union % BLOCK_BYTES
                or not max(kv) <= union <= sum(kv)
            ):
                raise ValueError("Invalid shared KV bytes")
        for j in range(count):
            step = steps[cursor + j]
            if (
                step["kv_bytes"] != kv[j]
                or step["expert_bytes"] != DEMAND
                or "expert_file_bytes" in step
            ):
                raise ValueError("Invalid paired step accounting")
        union = r["expert_union_bytes"]
        fetched = r["expert_file_bytes"]
        if not (
            type(union) is int
            and type(fetched) is int
            and DEMAND <= union <= width * DEMAND
            and 0 <= fetched <= union
            and not union % ROW
            and not fetched % ROW
            and (slots or fetched == union)
        ):
            raise ValueError("Invalid verification expert reads")
        cursor += count
    if cursor != len(steps):
        raise ValueError("Missing verification round")


def block_acceptance(target, proposals):
    """Keep correct guesses and the next target output, stopping at any EOS."""
    if not 1 <= len(target) <= 8 or len(target) != len(proposals) + 1:
        raise ValueError("Wrong target width for this draft")
    for i, guess in enumerate(proposals):
        if target[i] in STOP or target[i] != guess:
            return i + 1
    return len(target)
