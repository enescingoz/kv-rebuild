"""Small synthetic event traces independent of the larger benchmark fixture."""

import json
import unittest
from pathlib import Path

import numpy as np

from ask_history import matches
from cone import Tape
from eval_events import summarize
from event_memory import EventMemory, build_events


class Decoder:
    def decode(self, ids, *, skip_special_tokens):
        return bytes(ids).decode()


def embed(keys):
    # Isolate reader behavior from the weights. Two known vectors coincide.
    result = np.zeros((len(keys), 384), dtype=np.float32)
    for i, key in enumerate(keys):
        result[i, 0 if key in {"roads", "highways"} else 1] = 1
    return result


def journal(*texts):
    spans = []
    body = bytearray()
    for text in texts:
        start = len(body)
        body.extend(text.encode())
        spans.append((start, len(body)))
    tape = Tape.build([list(body)])
    docs = [(*span, text) for span, text in zip(spans, texts, strict=True)]
    blob = build_events(Decoder(), tape, embed, documents=docs)
    return EventMemory(Decoder(), tape, blob, embed), spans, blob


class EventTests(unittest.TestCase):
    def test_reconstruct_order_from_months(self):
        reader, ranges, _ = journal(
            "In November, Ivo became the on-call contact for roads.",
            "In March, Nina took over as duty officer for roads.",
            "In July, the pager for roads is Marta.",
            "In October, the manager for roads became Will.",
        )
        self.assertEqual(reader.ask("Who is the contact for roads?").answer, "Ivo")
        earlier = reader.ask("Who was previously on call for roads?")
        self.assertEqual(earlier.answer, "Marta")
        self.assertEqual(earlier.evidence, (ranges[1], ranges[2], ranges[0]))
        self.assertEqual(reader.ask("Who supervises roads?").answer, "Will")

    def test_follow_links_in_either_direction(self):
        reader, ranges, _ = journal(
            "Team Quartz works from Oslo.",
            "The Red crew held a seminar in Boston.",
            "Team Quartz inspects roads.",
            "Team Quartz held a seminar in Porto.",
        )
        site = reader.ask("Where is the crew that checks roads headquartered?")
        self.assertEqual((site.answer, site.evidence), ("Oslo", (ranges[2], ranges[0])))
        event = reader.ask("Where was the seminar hosted by the group reviewing roads?")
        self.assertEqual(
            (event.answer, event.evidence), ("Porto", (ranges[2], ranges[3]))
        )

    def test_role_filter_and_semantic_bridge(self):
        reader, ranges, blob = journal(
            "Rene manages roads.", "Luz is the deputy for roads."
        )
        self.assertNotIn(b"Rene", blob)
        self.assertNotIn(b"Luz", blob)
        result = reader.ask("Who oversees highways?")
        self.assertEqual((result.answer, result.evidence), ("Rene", (ranges[0],)))
        self.assertEqual(reader.ask("Who is the backup for roads?").answer, "Luz")
        self.assertEqual(reader.ask("Who leads orchards?").answer, "Unknown")

    def test_abstain_on_ambiguous_or_missing_facts(self):
        reader, _, _ = journal(
            "In June, Matt was on call for roads.",
            "In June, Sam was on call for roads.",
            "Team Raven reviews roads.",
            "Rene manages roads.",
            "Matt is not the deputy for roads.",
        )
        for q in (
            "Who is on call for roads?",
            "Who was the previous manager for roads?",
            "Who is the deputy for roads?",
            "Where is the group reviewing roads based?",
            "Who does not lead roads?",
            "Is the bridge open?",
        ):
            self.assertEqual(reader.ask(q).answer, "Unknown", q)

    def test_archive_binding(self):
        reader, _, blob = journal("Rene manages roads.")
        with self.assertRaises(ValueError):
            EventMemory(Decoder(), reader.tape, blob[:-1], embed)
        with self.assertRaises(ValueError):
            EventMemory(Decoder(), Tape.build([[1]]), blob, embed)
        # A posting must be supported by what is actually stored at that span.
        bad = build_events(
            Decoder(), reader.tape, embed, documents=[(1, 8, "Rene manages roads.")]
        )
        with self.assertRaises(ValueError):
            EventMemory(Decoder(), reader.tape, bad, embed).ask("Who manages roads?")


class RecordedEvents(unittest.TestCase):
    def test_scores_and_baseline_identity(self):
        folder = Path(__file__).resolve().parents[2] / "runs" / "dev"
        test, dev, original = [
            json.loads((folder / f"{name}.json").read_text())
            for name in ("events-test", "events-dev", "comments")
        ]
        self.assertEqual(dev["code_sha256"], test["code_sha256"])
        self.assertEqual(
            dev["weights_and_tokenizer_sha256"], test["weights_and_tokenizer_sha256"]
        )
        self.assertNotEqual(dev["tape_sha256"], test["tape_sha256"])
        for field in (
            "tokens",
            "tape_bytes",
            "tape_sha256",
            "candidates",
            "candidate_source",
        ):
            self.assertEqual(test[field], original[field])
        for current, old in zip(test["questions"], original["questions"], strict=True):
            for field in ("kind", "question", "evidence"):
                self.assertEqual(current[field], old[field])
            self.assertEqual(current["answer"], old["expected"])
        for data in (dev, test):
            rows = data["questions"]
            self.assertEqual(len({q["question"] for q in rows}), 48)
            self.assertEqual(
                data["tape_plus_index_bytes"], data["tape_bytes"] + data["index_bytes"]
            )
            for row in rows:
                cited = row["reply"]["evidence"]
                self.assertEqual(
                    row["correct"], matches(row["reply"]["answer"], row["answer"])
                )
                self.assertEqual(
                    row["retrieved"], all(span in cited for span in row["evidence"])
                )
                for a, b in cited:
                    self.assertTrue(0 <= a < b <= data["tokens"])
            self.assertEqual(data["summary"], summarize(rows))
