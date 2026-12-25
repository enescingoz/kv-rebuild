"""Build a local old-fact evaluation suite from an existing memory store.

This selects assistant messages from the earliest fraction of the history
(by timestamp), finds code/number-like identifiers (e.g. ``123456``,
``CTR-8841-992B``), masks one in a short excerpt, and asks what value belonged
in the blank.  It also adds a few deliberately unanswerable questions so
refusal behaviour is measured alongside recall and citation support.

Susceptible outputs are private: generated suites contain fragments of the
user's history.  Write them to an ignored directory such as
``memory_results/`` and never commit them.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from .store import MemoryStore

CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{5,}(?![A-Za-z0-9])")
UNANSWERABLE = [
    "What is the capital of the fictional country Zorgonia?",
    "What was the budget for the Mars colony office in 2027?",
    "Which color code did we choose for project ZZ-NOPE-9999?",
    "What is the emergency launch code for the lunar base?",
]


def build_old_fact_suite(store, out_path, *, fraction=0.30, max_items=25, seed=7,
                         max_chars=18000):
    rows = store.conn.execute(
        "SELECT id, ts, text_sha, text_len FROM messages "
        "WHERE role = 'assistant' AND kind = 'message' AND ts IS NOT NULL "
        "AND text_len BETWEEN 80 AND ? ORDER BY ts",
        (max_chars,),
    ).fetchall()
    if not rows:
        raise ValueError("No timestamped assistant messages to sample")
    cutoff = rows[max(0, min(len(rows) - 1, int(len(rows) * fraction)))]["ts"]
    candidates = []
    for r in rows:
        if r["ts"] >= cutoff:
            break
        text = store.get_text(r["text_sha"])
        codes = [
            c for c in CODE_RE.findall(text)
            if len(c) >= 5 and sum(ch.isdigit() for ch in c) >= 3 and len(c) <= 40
        ]
        if not codes:
            continue
        code = max(codes, key=len)
        candidates.append((r, text, code))
    g = random.Random(seed)
    g.shuffle(candidates)
    suite, seen = [], set()
    for r, text, code in candidates:
        if code in seen:
            continue
        seen.add(code)
        idx = text.find(code)
        if idx < 0:
            continue
        lo, hi = max(0, idx - 180), min(len(text), idx + len(code) + 180)
        excerpt = re.sub(r"\s+", " ", text[lo:hi].replace(code, "____")).strip()
        suite.append({
            "id": f"old-{r['id']}",
            "question": (
                f'In an older conversation, someone wrote: "{excerpt}" '
                "What exact value was in place of ____?"
            ),
            "expected": code,
            "evidence": code,
            "answerable": True,
            "filters": {"as_of": cutoff},
        })
        if len(suite) >= max_items:
            break
    for i, q in enumerate(UNANSWERABLE):
        suite.append({"id": f"unans-{i}", "question": q, "answerable": False})
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in suite:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "suite": str(out),
        "rows": len(suite),
        "answerable": len(suite) - len(UNANSWERABLE),
        "cutoff": cutoff,
        "candidate_messages": len(candidates),
        "old_messages_considered": sum(1 for r in rows if r["ts"] < cutoff),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", default="~/.kv-rebuild-memory/memory.sqlite3")
    p.add_argument("--out", required=True)
    p.add_argument("--fraction", type=float, default=0.30)
    p.add_argument("--max-items", type=int, default=25)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    with MemoryStore(a.db) as store:
        print(json.dumps(build_old_fact_suite(
            store, a.out, fraction=a.fraction, max_items=a.max_items, seed=a.seed
        ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
