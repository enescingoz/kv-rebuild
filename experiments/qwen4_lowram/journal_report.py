"""CPU-only checks for the short-turn save experiment."""

import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from .rewind_report import ROOT

FOLDER = ROOT.parents[1] / "research" / "live"
PREFIX_HASHES = {
    0: hashlib.sha256(b"").hexdigest(),
    4096: "187440945ee836ca4b54abdf083ad1bd33e366f470f3d4ba960639a6a3e469bb",
    491520: "f1575e7ca63f3918983fa68ce68d3a37287b5178613b6cb944d810adcc43056a",
}
TURNS = (
    ("serial", "The access code is ORCHID-254. What is the code?"),
    ("serial", "Repeat it in a sentence, please."),
    ("mtp", "What does RAM stand for? Write less than fifteen words."),
    (
        "edit",
        """Replace the word green with cyan here and repeat the four lines verbatim. Print only the resulting text.
1. red over green and blue.
2. green over orange and white.
3. green over green and yellow.
4. green over black and yellow.""",
    ),
    ("serial", "What was the original access code?"),
)
PROMPTS = hashlib.sha256(json.dumps(TURNS).encode()).hexdigest()


def matches(data):
    if data["prompts_sha256"] != PROMPTS or len(data["turns"]) != len(TURNS):
        raise ValueError("Changed prompts or missing turns")
    offset = data["prefix"]
    if offset not in (0, 4096, 491520) or data["max_context"] != 524288:
        raise ValueError("Unexpected history or limit")
    ref = json.loads((ROOT / "reference.json").read_bytes())
    if data["revision"] != ref["revision"]:
        raise ValueError("Changed checkpoint")
    pattern = r"[0-9a-f]{64}"
    if data["prefix_sha256"] != PREFIX_HASHES[offset]:
        raise ValueError("Unexpected source history")
    total = 0
    for (method, _), row in zip(TURNS, data["turns"], strict=True):
        if (
            row["method"] != method
            or row["input_tokens"] < 1
            or not 1 < row["predictions"] <= 64
        ):
            raise ValueError("Unexpected turn")
        n = row["input_tokens"] + row["predictions"] - 1
        if (
            row["start"] != offset
            or row["end"] != offset + n
            or row["end"] > data["max_context"]
        ):
            raise ValueError("Broken turn chain")
        total += row["predictions"]
        offset += n
        for field in (
            "input_sha256",
            "prediction_sha256",
            "state_sha256",
            "restored_sha256",
            "ids_sha256",
        ):
            a, b = [row[k][field] for k in ("snapshot", "compact")]
            if not isinstance(a, str) or not re.fullmatch(pattern, a) or a != b:
                raise ValueError(f"Different {field}")
        for k, v in (("snapshot", 2), ("compact", 3)):
            x = row[k]
            if x["mode"] != (method if k == "compact" else "serial"):
                raise ValueError("Unexpected decoder")
            if x["version"] != v or x["state_sha256"] != x["restored_sha256"]:
                raise ValueError("Wrong format or restore")
            if any(
                not math.isfinite(x[m]) or x[m] <= 0
                for m in ("save_seconds", "restore_seconds", "peak_bytes")
            ):
                raise ValueError("Missing time or peak")
            if (
                type(x["passes"]) is not int
                or type(x["rejected"]) is not int
                or not 1 <= x["passes"] <= row["predictions"] - 1
                or x["rejected"] < 0
                or row["predictions"] - 1 + x["rejected"]
                > x["passes"] * {"serial": 1, "mtp": 2, "edit": 8}[x["mode"]]
            ):
                raise ValueError("Invalid proposal count")
            if x["payload_bytes"] < (64_536_592 if v == 2 else 122880 * n):
                raise ValueError("Incomplete state")
            if any(
                type(x[m]) is not int or x[m] < 0
                for m in (
                    "write_bytes",
                    "logical_writes",
                    "read_bytes",
                    "payload_bytes",
                    "appended_bytes",
                    "manifest_bytes",
                )
            ):
                raise ValueError("Invalid byte count")
            size = (
                ((offset // 4 - row["start"] // 4) * 4 * 21120) if data["prefix"] else 0
            )
            if x["appended_bytes"] != size:
                raise ValueError("Missing historical writes")
    if not data["verified"]:
        raise ValueError("Final file audit missing")
    return total


def stats(report):
    result = {"predictions": matches(report)}
    for key in ("snapshot", "compact"):
        rows = [x[key] for x in report["turns"]]
        payload = sum(
            x["payload_bytes"] + x["appended_bytes"] + x["manifest_bytes"] for x in rows
        )
        result[key] = {
            "save_bytes": payload,
            "process_writes": sum(x["write_bytes"] for x in rows),
            "logical_writes": sum(x["logical_writes"] for x in rows),
            "median_save_s": statistics.median(x["save_seconds"] for x in rows),
            "median_open_s": statistics.median(x["restore_seconds"] for x in rows),
        }
    return result


if __name__ == "__main__":
    import sys

    paths = [Path(s) for s in sys.argv[1:]] or [
        FOLDER / f"journal-{p}.json" for p in (0, 491520)
    ]
    for path in paths:
        print(path.name, json.dumps(stats(json.loads(path.read_bytes())), indent=2))
