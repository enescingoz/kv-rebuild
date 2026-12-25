import os
import tempfile
import unittest
from pathlib import Path

from memory import MemoryStore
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
