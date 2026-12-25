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


def build_user_question_suite(store, out_path, *, fraction=0.30, max_items=25, seed=7,
                              max_chars=18000):
    """Pair real old user requests with the next assistant reply containing a code.

    The question text is the user's original wording, so it requires semantic
    retrieval rather than quoting the answer message.  This is a local private
    suite; only aggregate metrics should be published.
    """
    rows = store.conn.execute(
        "SELECT u.id AS user_id, u.session_id, u.ts, u.text_sha AS user_sha, "
        "u.text_len AS user_len, a.id AS asst_id, a.text_sha AS asst_sha, "
        "a.text_len AS asst_len FROM messages u JOIN messages a "
        "ON a.session_id = u.session_id AND a.seq = u.seq + 1 "
        "WHERE u.role = 'user' AND a.role = 'assistant' AND u.ts IS NOT NULL "
        "AND u.text_len BETWEEN 20 AND 2000 AND a.text_len BETWEEN 80 AND ? "
        "ORDER BY u.ts",
        (max_chars,),
    ).fetchall()
    if not rows:
        raise ValueError("No adjacent old user/assistant pairs")
    cutoff = rows[max(0, min(len(rows) - 1, int(len(rows) * fraction)))]["ts"]
    candidates = []
    for r in rows:
        if r["ts"] >= cutoff:
            break
        user_text = store.get_text(r["user_sha"])
        asst_text = store.get_text(r["asst_sha"])
        codes = [
            c for c in CODE_RE.findall(asst_text)
            if len(c) >= 5 and sum(ch.isdigit() for ch in c) >= 3
            and len(c) <= 40 and c not in user_text
        ]
        if codes:
            candidates.append((r, user_text, max(codes, key=len)))
    g = random.Random(seed)
    g.shuffle(candidates)
    suite, seen = [], set()
    for r, q, code in candidates:
        if code in seen:
            continue
        seen.add(code)
        suite.append({
            "id": f"userq-{r['user_id']}",
            "question": q.strip(),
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
        "suite": str(out), "kind": "user-questions", "rows": len(suite),
        "answerable": len(suite) - len(UNANSWERABLE), "cutoff": cutoff,
        "candidate_pairs": len(candidates),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", default="~/.kv-rebuild-memory/memory.sqlite3")
    p.add_argument("--out", required=True)
    p.add_argument("--fraction", type=float, default=0.30)
    p.add_argument("--max-items", type=int, default=25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--kind", default="facts", choices=["facts", "questions"])
    a = p.parse_args(argv)
    with MemoryStore(a.db) as store:
        fn = build_old_fact_suite if a.kind == "facts" else build_user_question_suite
        print(json.dumps(fn(store, a.out, fraction=a.fraction, max_items=a.max_items,
                            seed=a.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
