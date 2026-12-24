"""Create and branch a stock-context dense archive for a user-supplied tape."""

from time import perf_counter

from dense_archive import DenseArchive, Fork, prefill
from dense_reference import BLOCK, CONTEXT, digest, identity
from native import BYTES_PER_POSITION


def describe(model_path, tape):
    if not 0 < tape.size <= CONTEXT:
        raise ValueError(f"Dense sessions support 1 to {CONTEXT} tokens")
    info = identity(model_path, tape, tape.read(0, tape.size))
    info["tokenizer_sha256"] = digest(model_path / "tokenizer.json")
    return info


def build(model, model_path, tape, directory):
    info = describe(model_path, tape)
    start = perf_counter()
    blocks, _ = prefill(model, tape.read(0, tape.size), directory, info, progress=False)
    return {
        "attention": "dense",
        "tokens": tape.size,
        "kv_file_bytes": info["kv_bytes"],
        "blocks": len(blocks),
        "last": blocks[-1],
        "build_s": perf_counter() - start,
    }


def branch(model, tape, archive, end, suffix, count):
    """Match a stock pass over the chosen prefix, then append suffix as a new call.

    A partial block from the original prompt may have been computed in a
    differently shaped BF16 matrix. Re-evaluate just the partial block. Without
    a suffix we also need the last hidden vector, absent from the disk cache.
    """
    if (
        not 0 < end <= tape.size
        or tape.size != archive.size
        or count < 1
        or end + len(suffix) + count - 1 > CONTEXT
    ):
        raise ValueError("Branch exceeds the tape or model context")
    prefix = (end if len(suffix) else end - 1) // BLOCK * BLOCK
    before = archive.bytes_read
    start = perf_counter()
    fork = Fork(model, archive, prefix)
    if prefix < end:
        result = fork.step(tape.read(prefix, end))
    if len(suffix):
        result = fork.step(suffix)
    first = perf_counter() - start
    scores = [result]
    for _ in range(count - 1):
        scores.append(fork.step([scores[-1]["token"]]))
    elapsed = perf_counter() - start
    read = archive.bytes_read - before
    calls = count + int(prefix < end and len(suffix) > 0)
    if read != prefix * BYTES_PER_POSITION * calls:
        raise RuntimeError("Unexpected dense read volume")
    return {
        "attention": "dense",
        "end": end,
        "suffix_tokens": len(suffix),
        "original_positions_replayed": end - prefix,
        "kv_file_bytes": archive.size * BYTES_PER_POSITION,
        "kv_read_bytes": read,
        "first_prediction_s": first,
        "prediction_s": elapsed,
        "tokens": [r["token"] for r in scores],
        "scores": scores,
    }


def resume(model, model_path, tape, directory, end, suffix, count):
    start = perf_counter()
    archive = DenseArchive(directory, describe(model_path, tape))
    opened = perf_counter() - start
    return {
        **branch(model, tape, archive, end, suffix, count),
        "open_and_validate_s": opened,
    }
