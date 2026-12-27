"""Audit a multi-turn session before reporting sustained single-user speed."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from .audit import compare_predictions, require
from .rounds import DEMAND, ROW
from .timing import timing


def summarize(chat, reference):
    require(
        chat.get("session") is True and len(chat["results"]) > 1,
        "A conversation with follow-up turns is required",
    )
    parity = compare_predictions(chat, reference)
    slots = chat.get("expert_slots", 0)
    require(
        isinstance(slots, int)
        and (slots == 0 or 8 <= slots <= 256)
        and (not slots or 1 <= chat["workers"] <= 16),
        "Invalid expert cache",
    )
    head = chat.get("mtp_head", "split")
    require(
        head == "split" or (head in ("dual", "audit") and chat.get("mtp") is True),
        "Invalid MTP output projection",
    )
    warm = chat.get("warm_prompts", False)
    require(type(warm) is bool and (not warm or slots > 0), "Invalid prompt cache")
    require(
        math.isfinite(chat["setup_seconds"]) and chat["setup_seconds"] > 0,
        "Invalid setup time",
    )
    rows = chat["results"]
    requested_prompts = 0
    fetched_prompts = 0
    for result in rows:
        first, _, _ = timing(result)
        prompt = result["steps"][0]
        requested = prompt["expert_bytes"]
        loaded = prompt.get("expert_file_bytes", requested)
        require(
            DEMAND <= requested <= 40 * min(256, 8 * result["input_count"]) * ROW
            and 0 <= requested - loaded <= 40 * slots * ROW
            and (requested_prompts or loaded == requested),
            "Invalid prompt reads",
        )
        requested_prompts += requested
        fetched_prompts += loaded
        if "submit_to_first_s" in result or "submit_to_finish_s" in result:
            require(
                "submit_to_first_s" in result and "submit_to_finish_s" in result,
                "Incomplete display timing",
            )
            require(
                first <= result["submit_to_first_s"] <= result["submit_to_finish_s"]
                and result["submit_to_finish_s"] >= result["seconds"]
                and math.isfinite(result["submit_to_finish_s"]),
                "Invalid display time",
            )
        for i, step in enumerate(result["steps"]):
            # All 40 routers use eight original quantized rows at decode.
            logical = step["expert_bytes"]
            require(
                isinstance(logical, int)
                and logical % ROW == 0
                and (not i or logical == DEMAND)
                and ("expert_file_bytes" in step)
                == bool(slots and (not i or not chat.get("mtp"))),
                "Invalid expert accounting",
            )
        if "device_busy_percent" in result:
            require(
                isinstance(result["disk_read_bytes"], int)
                and result["disk_read_bytes"] >= 0
                and all(
                    isinstance(x, int) and 0 <= x <= 100
                    for x in result["device_busy_percent"]
                ),
                "Invalid device reading",
            )
    for name in ("peak_process_bytes", "peak_mlx_bytes", "peak_resident_bytes"):
        require(isinstance(chat[name], int) and chat[name] > 0, "Missing memory peak")
    # A one-word lookup cannot qualify as the sustained reply.
    long = max(rows, key=lambda x: x["visible_tokens"])
    count = long["visible_tokens"]
    require(count >= 64, "Expected at least 64 visible tokens in one response")
    steps = long["steps"][:count]
    intervals = [b["elapsed"] - a["elapsed"] for a, b in pairwise(steps)]
    decode = steps[1:]
    expert = sum(x["expert_bytes"] for x in decode)
    fetched = sum(x.get("expert_file_bytes", x["expert_bytes"]) for x in decode)
    kv = sum(x["kv_bytes"] for x in decode)
    block_stats = {}
    unique = kv
    if chat.get("mtp"):
        # Include every pass needed to emit the long reply. Even a rejected
        # second row incurs real work. Omit a separate stop-only pass.
        consumed = verified = accepted = passes = 0
        expert = fetched = kv = unique = 0
        for block in long["rounds"]:
            if consumed >= len(decode):
                break
            passes += 1
            consumed += block["kept"]
            verified += len(block["kv_bytes"])
            accepted += block["kept"] - 1
            kv += sum(block["kv_bytes"])
            unique += block.get("kv_union_bytes", sum(block["kv_bytes"]))
            expert += block["expert_union_bytes"]
            fetched += block["expert_file_bytes"]
        block_stats = {
            "verification_passes": passes,
            "verified_positions": verified,
            "accepted_proposals": accepted,
            "visible_tokens_per_pass": len(decode) / passes,
        }
    require(expert > 0 and 0 <= fetched <= expert, "Invalid expert reads")
    file_reads = long.get("disk_read_bytes")
    samples = long.get("device_busy_percent", [])
    return {
        "matched_predictions": parity["predictions"],
        "setup_s": chat["setup_seconds"],
        "turns": len(rows),
        "visible_tokens": parity["visible_tokens"],
        "median_first_s": median(
            x.get("submit_to_first_s", x["first_seconds"]) for x in rows
        ),
        "session_output_tok_s": parity["visible_tokens"]
        / sum(x.get("submit_to_finish_s", x["seconds"]) for x in rows),
        "reply_tokens": count,
        "reply_decode_tok_s": long["decode_visible_per_s"],
        "reply_total_s": long.get("submit_to_finish_s", long["seconds"]),
        "reply_ttft_s": long.get("submit_to_first_s", long["first_seconds"]),
        "p95_gap_ms": 1000 * sorted(intervals)[math.ceil(0.95 * len(intervals)) - 1],
        "process_gb": chat["peak_process_bytes"] / 1e9,
        "mlx_gb": chat["peak_mlx_bytes"] / 1e9,
        "reply_device_busy_pct": mean(samples) if samples else None,
        "reply_disk_read_gb": file_reads / 1e9 if file_reads is not None else None,
        "decode_requested_kv_mb": kv / len(decode) / 1e6,
        "decode_read_kv_mb": unique / len(decode) / 1e6,
        "decode_requested_experts_mb": expert / len(decode) / 1e6,
        "decode_read_experts_mb": fetched / len(decode) / 1e6,
        "expert_hit_fraction": 1 - fetched / expert,
        "prompt_requested_experts_gb": requested_prompts / 1e9,
        "prompt_read_experts_gb": fetched_prompts / 1e9,
        **block_stats,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("chat", type=Path, nargs="+")
    args = p.parse_args()
    reference = json.loads(args.reference.read_bytes())
    for name in args.chat:
        record = json.loads(name.read_bytes())
        print(name.name)
        print(json.dumps(summarize(record, reference), indent=2))


if __name__ == "__main__":
    main()
