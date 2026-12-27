"""Deterministic chat history. No model-supplied Python files are executed."""

import ast
import hashlib
import json
import random
from pathlib import Path

import numpy as np

# Corresponds to the pinned Qwen4ChatEncoder with thinking off, one user turn.
START = [
    248045,
    8678,
    198,
    24342,
    286,
    4879,
    369,
    716,
    310,
    974,
    13,
    248046,
    198,
    248045,
    846,
    198,
]
END = [248046, 198, 248045, 74455, 198, 248068, 248069]
STOP = (248046, 248044)
LIMIT = 1048576
MAX_PREFIX = 1000000
SEED = 31704012
CHECKS = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}


def encoder(model):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    model = Path(model)
    for name, checksum in CHECKS.items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected tokenizer file {name}")
    src = ast.parse((model / "tokenization_qwen4.py").read_bytes())
    pat = next(
        ast.literal_eval(node.value)
        for node in ast.walk(src)
        if isinstance(node, ast.Assign)
        and any(getattr(x, "id", "") == "pat_str" for x in node.targets)
    )
    data = json.loads((model / "tokenizer_config.json").read_bytes())
    reserved = {v["content"]: int(i) for i, v in data["added_tokens_decoder"].items()}
    return tiktoken.Encoding(
        name="qwen4",
        pat_str=pat,
        mergeable_ranks=load_tiktoken_bpe(str(model / "tiktoken.model")),
        special_tokens=reserved,
    )


ANCHORS = [
    (200, "emerald", "Halley"),
    (3060, "coral", "Portland"),
    (32768, "indigo", "Kingston"),
    (64000, "ivory", "Oxford"),
    (126000, "crimson", "Preston"),
    (250000, "violet", "Dover"),
    (498000, "silver", "Kent"),
    (742000, "amber", "York"),
    (907000, "ruby", "Brighton"),
    (999000, "sapphire", "Durham"),
]


def history(enc, n):
    if not 0 < n <= MAX_PREFIX:
        raise ValueError("Prefix length outside the experiment")
    start = START + enc.encode_ordinary(
        "Railway operations log. Read the records below, then answer the question at the end.\n"
    )
    rng = random.Random(SEED)
    positions = []
    cities = [
        "Paris",
        "Bristol",
        "Lincoln",
        "Berlin",
        "Vienna",
        "Cardiff",
        "Swansea",
        "London",
        "Leeds",
        "Florence",
        "Milan",
        "Madrid",
        "Denver",
        "Boston",
        "Lisbon",
        "Nantes",
    ]
    while len(start) < n:
        if len(positions) < len(ANCHORS) and len(start) >= ANCHORS[len(positions)][0]:
            _, color, station = ANCHORS[len(positions)]
            positions.append((len(start), color, station))
            record = f"Special service: The {color} train departed from station {station} at {rng.randrange(24):02d}:{rng.randrange(60):02d}.\n"
        else:
            train = rng.randrange(1000, 99999)
            a, b = rng.sample(cities, 2)
            hh = rng.randrange(24)
            mm = rng.randrange(60)
            remark = rng.choice(
                [
                    "Departed on time.",
                    "Platform changed.",
                    "No delays.",
                    "Tickets checked.",
                    "Arrival confirmed.",
                    "Running late.",
                ]
            )
            record = f"{hh:02d}:{mm:02d} Train {train} from {a} to {b}, platform {rng.randrange(1, 23)}. {remark}\n"
        start.extend(enc.encode_ordinary(record))
    return np.array(start[:n], dtype="<u4"), positions


def ask(enc, question):
    return enc.encode_ordinary("\n" + question) + END


def question(color):
    return (
        f"What was the departure station for the {color} train? Output its name only."
    )
