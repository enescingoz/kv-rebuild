"""Conservative unit-aware comparison for explicit duration labels only."""

import re

from elapsed_time import UNITS


def quantity(text, unit):
    """One non-negative integer, optionally qualified with the requested unit."""
    m = re.fullmatch(
        rf"(\d+)(?:\s+{unit[:-1]}s?)?(?:\s+ago)?[.!]?", str(text).strip(), re.IGNORECASE
    )
    return int(m[1]) if m else None


def allowed(label, unit):
    """Accept a second value only if the reference explicitly allows it."""
    value = quantity(label, unit)
    if value is not None:
        return [value]
    pair = re.fullmatch(
        r"(.+?)\.\s+(.+?)\s+\(including the last day\) is also acceptable\.?",
        str(label).strip(),
        re.IGNORECASE,
    )
    if not pair:
        return []
    values = [quantity(v, unit) for v in pair.groups()]
    if None in values or values[1] != values[0] + 1:
        return []
    return values


def compare(question, text, label):
    match = UNITS.match(question)
    if not match:
        raise ValueError("Need an elapsed-time question with specified units")
    unit = match[1].lower()
    valid = allowed(label, unit)
    return {"accepted_values": len(valid), "match": quantity(text, unit) in valid}
