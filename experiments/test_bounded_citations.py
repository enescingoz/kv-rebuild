"""Check the citation grammar and logit masking without loading a model."""

import unittest
from unittest.mock import patch

import mlx.core as mx

from bounded_citations import CitationMask, options, read, retry


class Tokenizer:
    alphabet = ("Sources", "Unknown", " ", "\n", "Answer", ",", *"0123456789")
    eos_token_ids = (16,)

    def encode(self, part, **kwargs):
        return [self.alphabet.index(part)]

    def decode(self, tokens):
        return "".join(self.alphabet[i] for i in tokens)

    def apply_chat_template(self, *args, **kwargs):
        return [19, 18]


class MaskTests(unittest.TestCase):
    def test_all_legal_lists(self):
        for size in range(1, 5):
            queue = [""]
            answers = 0
            while queue:
                prefix = queue.pop()
                valid = options(prefix, size)
                if valid is None:
                    self.assertTrue(prefix.endswith("\nAnswer"))
                    refs = prefix.split("\n")[0].split()[1].split(",")
                    self.assertEqual(len(set(refs)), len(refs))
                    self.assertTrue(all(1 <= int(k) <= size for k in refs))
                    answers += 1
                else:
                    queue.extend(prefix + part for part in valid)
            self.assertEqual(answers, [1, 4, 15, 64][size - 1])

    def test_shared_digit_prefix(self):
        self.assertEqual(options("", 0), ["Unknown"])
        self.assertEqual(options("Unknown", 9), [])
        self.assertEqual(options("Sources 1,1", 12), list("012"))
        self.assertEqual(options("Sources 1,10,1", 12), list("12"))
        for bad in ("Sources 0", "Sources 2,2\n", "Sources 5,2", "Sources 1,\n"):
            with self.assertRaises(ValueError):
                options(bad, 4)

    def test_model_can_only_choose_allowed_values(self):
        tok = Tokenizer()
        mask = CitationMask(tok, 2, 12)
        with mx.stream(mx.cpu):
            scores = mx.arange(20, dtype=mx.float32)[None]
            prefix = [19, 18]
            for part in ["Sources", " ", "1", ",", "1", "0", "\n", "Answer"]:
                result = mask(mx.array(prefix), scores)
                allowed = options(tok.decode(prefix[2:]), 12)
                self.assertEqual(
                    [v for v, s in enumerate(result.tolist()[0]) if s == v],
                    sorted(tok.encode(p)[0] for p in allowed),
                )
                prefix.extend(tok.encode(part))
            self.assertIs(mask(mx.array(prefix), scores), scores)
            self.assertIs(mask(mx.array(prefix + [17]), scores), scores)
            mask = CitationMask(tok, 2, 12)
            self.assertEqual(mx.argmax(mask(mx.array([19, 18, 1]), scores)).item(), 16)

    def test_retries_only_invalid_replies(self):
        with (
            patch("bounded_citations.ask") as first,
            patch("bounded_citations.retry") as second,
        ):
            for state in ("answered", "unknown"):
                first.return_value = {"status": state}
                self.assertFalse(read(None, [], "", "")["retried"])
            second.assert_not_called()
            first.return_value = {"status": "invalid"}
            second.return_value = {"status": "unknown"}
            self.assertEqual(
                read(None, [], "", ""), {"status": "unknown", "retried": True}
            )
            second.assert_called_once()

    def test_first_complete_answer_line_or_fail(self):
        from types import SimpleNamespace

        r = {"text": "example", "date": "2024", "role": "user"}
        with patch("mlx_lm.stream_generate") as mocked:
            for text, reason, expected in [
                ("Sources 1\nAnswer green\nSources 2", None, "answered"),
                ("Sources 1\nAnswer gre", "length", "invalid"),
                ("Unknown", "stop", "unknown"),
                ("Sources 99\nAnswer blue", "stop", "invalid"),
            ]:
                mocked.return_value = [SimpleNamespace(text=text, finish_reason=reason)]
                item = retry((None, Tokenizer()), [r], "", "")
                self.assertEqual(item["status"], expected)
                self.assertEqual(item["sources"], [r] if expected == "answered" else [])


class TrialTests(unittest.TestCase):
    def test_reuse_unmodified_rows_and_require_complete_invalid_set(self):
        from retry_trial import merge

        sample = {
            "question": "Which day?",
            "date": "today",
            "archive": 0,
            "records": [
                {
                    "date": "yesterday",
                    "role": "user",
                    "session": 0,
                    "turn": 0,
                    "span": [0, 1],
                    "text": "Friday",
                }
            ],
        }
        label = {
            "question_id": "x",
            "question_type": "time",
            "question": "Which day?",
            "question_date": "today",
            "haystack_dates": ["yesterday"],
            "haystack_sessions": [
                [{"content": "Friday", "has_answer": True, "role": "user"}]
            ],
            "answer": "Friday",
            "answer_session_ids": ["a"],
            "haystack_session_ids": ["a"],
        }
        old = [
            {
                "status": s,
                "row": i,
                "sources": [],
                "type": "time",
                "archive": 0,
                "unanswerable": False,
                "seconds": 1.0,
                "prompt": 21,
                "exact": False,
            }
            for i, s in enumerate(("unknown", "invalid"))
        ]
        retries = [
            {
                "row": 1,
                "text": "Friday",
                "indices": [0],
                "status": "answered",
                "seconds": 0.4,
                "prompt": 21,
            }
        ]
        ranks = [{"row": i, "methods": {"fused": {"sessions": [0]}}} for i in range(2)]

        def scores(updates):
            return list(merge([sample] * 2, old, updates, [label] * 2, ranks))

        x, y = scores(retries)
        self.assertIs(x, old[0])
        self.assertTrue(y["exact"] and y["labelled_turns"])
        self.assertEqual((y["seconds"], y["retry_s"]), (1.4, 0.4))
        for bad in (
            [],
            retries * 2,
            [{**retries[0], "row": 0}],
            [{**retries[0], "prompt": 22}],
        ):
            with self.assertRaises(ValueError):
                scores(bad)
