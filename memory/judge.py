"""LLM-as-judge adapter for answer-quality evaluation.

This is a thin, reproducible client for an OpenAI-compatible chat-completions
endpoint.  It is used only for grading free-form answers; it does not affect
retrieval or citations.  Pin the judge model and keep the returned raw text so
scores can be audited and re-graded.

Set MEMORY_JUDGE_BASE_URL, MEMORY_JUDGE_API_KEY and MEMORY_JUDGE_MODEL.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request


def judge_prompt(question, expected, answer):
    return (
        "You are grading an answer to a question using only the reference answer. "
        "Return JSON with keys correct (boolean) and reason (short string). "
        "The answer is correct if it expresses the same factual meaning as the "
        "reference answer, even with different wording; it is incorrect if it is "
        "wrong, unsupported, or refuses when the reference answer exists.\n\n"
        f"Question: {question}\n"
        f"Reference answer: {expected}\n"
        f"Answer: {answer}\n"
        'Respond with JSON only, e.g. {"correct": true, "reason": "matches"}.'
    )


def parse_verdict(raw):
    text = (raw or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "correct" in obj:
            return bool(obj["correct"]), str(obj.get("reason", ""))
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "correct" in obj:
                return bool(obj["correct"]), str(obj.get("reason", ""))
        except Exception:
            pass
    low = text.lower()
    if re.search(r"\bcorrect\b\s*[:=]?\s*(true|yes)", low) or low.startswith("yes"):
        return True, text[:300]
    if re.search(r"\bcorrect\b\s*[:=]?\s*(false|no)", low) or low.startswith("no"):
        return False, text[:300]
    raise ValueError(f"Could not parse judge verdict: {text[:200]!r}")


def judge_answer(question, expected, answer, *, base_url=None, api_key=None,
                 model=None, timeout=None):
    base = (base_url or os.environ.get("MEMORY_JUDGE_BASE_URL")
            or os.environ.get("MEMORY_READER_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    key = api_key or os.environ.get("MEMORY_JUDGE_API_KEY") or os.environ.get("MEMORY_READER_API_KEY")
    model = model or os.environ.get("MEMORY_JUDGE_MODEL") or os.environ.get("MEMORY_READER_MODEL")
    if not key or not model:
        raise RuntimeError("Configure MEMORY_JUDGE_API_KEY and MEMORY_JUDGE_MODEL (or reader variables)")
    timeout = float(timeout or os.environ.get("MEMORY_JUDGE_TIMEOUT", "60"))
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": judge_prompt(question, expected, answer)}],
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Judge API HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
    raw = str(payload["choices"][0]["message"]["content"]).strip()
    correct, reason = parse_verdict(raw)
    return {"correct": correct, "reason": reason, "raw": raw, "model": model}


def judge_suite(items, *, base_url=None, api_key=None, model=None):
    """Judge a list of {question, expected, answer} dicts; returns (summary, rows)."""
    rows = []
    for item in items:
        try:
            verdict = judge_answer(
                item["question"], item["expected"], item.get("answer", ""),
                base_url=base_url, api_key=api_key, model=model,
            )
            rows.append({**item, "judge": verdict})
        except Exception as exc:
            rows.append({**item, "judge": {"correct": None, "error": str(exc)}})
    valid = [r for r in rows if r["judge"].get("correct") is not None]
    return {
        "n": len(rows),
        "judged": len(valid),
        "correct": sum(bool(r["judge"]["correct"]) for r in valid),
        "accuracy": round(sum(bool(r["judge"]["correct"]) for r in valid) / len(valid), 4) if valid else None,
    }, rows
