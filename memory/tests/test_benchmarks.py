import os
import tempfile
import unittest
from pathlib import Path

from memory import MemoryStore
from memory.benchmarks.codex_eval import _parse_json_array
from memory.benchmarks.longmemeval import evaluate_lme, ingest_lme, parse_lme_date
from memory.benchmarks.locomo import evaluate_locomo, ingest_locomo, parse_date
from memory.embed import BgeEmbedder


def toy_locomo():
    return [{
        "sample_id": "toy",
        "conversation": {
            "speaker_a": "Alice", "speaker_b": "Bob",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "I joined the robotics club."},
                {"speaker": "Bob", "dia_id": "D1:2", "text": "Great, what did you build?"},
                {"speaker": "Alice", "dia_id": "D1:3", "text": "A small motor controller."},
            ],
            "session_2_date_time": "9:00 am on 9 May, 2023",
            "session_2": [
                {"speaker": "Bob", "dia_id": "D2:1", "text": "The meeting is in room four."},
            ],
        },
        "qa": [
            {"question": "What did Alice build in robotics club?", "answer": "A small motor controller.",
             "evidence": ["D1:3"], "category": 4},
            {"question": "Where is the meeting?", "answer": "room four",
             "evidence": ["D2:1"], "category": 4},
        ],
    }]


class LocomoHelperTests(unittest.TestCase):
    def test_parse_date(self):
        self.assertEqual(parse_date("1:56 pm on 8 May, 2023"), "2023-05-08T13:56:00Z")
        self.assertIsNone(parse_date("garbage"))

    def test_ingest_and_evaluate_toy(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "locomo.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_locomo(store, toy_locomo())
                self.assertEqual(out["messages"], 4)
                self.assertEqual(out["sessions"], 2)
                from memory.index import build_embeddings

                build_embeddings(store, embedder="hash")
                rep = evaluate_locomo(store, toy_locomo(), top_k=5)
            s = rep["summary"]
            self.assertEqual(s["overall"]["n"], 2)
            self.assertEqual(s["overall"]["any_evidence_recall"], 1.0)
            self.assertEqual(s["overall"]["all_evidence_recall"], 1.0)


def toy_lme():
    return [{
        "question_id": "q1", "question_type": "single-session-user",
        "question": "What degree did I graduate with?", "answer": "Business Administration",
        "answer_session_ids": ["ans1"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 03:00"],
        "haystack_session_ids": ["ans1", "distractor"],
        "haystack_sessions": [
            [{"role": "user", "content": "I graduated with Business Administration."},
             {"role": "assistant", "content": "Congratulations!"}],
            [{"role": "user", "content": "The garden needs watering."},
             {"role": "assistant", "content": "I will water it."}],
        ],
    }]


class LongMemEvalHelperTests(unittest.TestCase):
    def test_parse_date(self):
        self.assertEqual(parse_lme_date("2023/05/20 (Sat) 02:21"), "2023-05-20T02:21:00Z")
        self.assertIsNone(parse_lme_date("bad"))

    def test_ingest_and_evaluate_toy(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "lme.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_lme(store, toy_lme(), "unused")
                self.assertEqual(out["questions"], 1)
                self.assertEqual(out["ingest"]["messages"], 4)
                from memory.index import build_embeddings

                build_embeddings(store, embedder="hash")
                rep = evaluate_lme(store, toy_lme(), "unused", message_k=10)
            s = rep["summary"]["overall"]
            self.assertEqual(s["n"], 1)
            self.assertEqual(s["any_recall@5"], 1.0)
            self.assertEqual(s["all_recall@5"], 1.0)


class CodexEvalHelperTests(unittest.TestCase):
    def test_parse_json_array(self):
        self.assertEqual(_parse_json_array('```json\n[{"id": "a", "answer": "x"}]\n```'),
                         [{"id": "a", "answer": "x"}])
        self.assertEqual(_parse_json_array('prefix [1, 2] suffix'), [1, 2])


class OptionalBgeTests(unittest.TestCase):
    def test_bge_embedding_if_available(self):
        path = Path(os.environ.get("MEMORY_BGE_MODEL", "~/models/compress_kv/dense")).expanduser()
        if not (path / "model.safetensors").exists():
            self.skipTest("BGE-small model not present")
        try:
            import mlx.core  # noqa: F401
        except Exception:
            self.skipTest("mlx not installed")
        e = BgeEmbedder(str(path))
        docs = e.embed_many([
            "Let us use color code 123456 for the dashboard.",
            "The cache limit is 512 entries.",
        ])
        q = e.embed_one("What color code did we choose for the dashboard?")
        self.assertEqual(docs.shape, (2, 384))
        sims = docs @ q
        self.assertGreater(float(sims[0]), float(sims[1]))


if __name__ == "__main__":
    unittest.main()
