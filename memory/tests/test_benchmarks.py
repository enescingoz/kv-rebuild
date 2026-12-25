import json
import os
import tempfile
import unittest
from pathlib import Path

from memory import MemoryStore
from memory.benchmarks.codex_eval import _lme_prepare, _parse_json_array, _reader_prompt, _read_jsonl
from memory.benchmarks.longmemeval import evaluate_lme, ingest_lme, parse_lme_date
from memory.benchmarks.infbench_sum import compute_scores as compute_summary_scores
from memory.benchmarks.locomo import evaluate_locomo, ingest_locomo, parse_date
from memory.benchmarks.memoryagentbench import (
    _parse_recsys_predictions, _recsys_recalls, chunk_text, clean_movie_name,
    ingest_mabench, normalize_answer, score_answer, split_facts, split_icl_examples,
)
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
        "question_date": "2023/05/21 (Sun) 03:00",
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

    def test_reader_prompt_includes_question_date(self):
        prompt = _reader_prompt([{
            "id": "q1", "question": "How many weeks ago?", "question_date": "2023-05-20T02:21:00Z",
            "evidence": [{"id": "1", "role": "user", "date": "2023-05-01T00:00:00Z", "text": "hi"}],
        }])
        self.assertIn("question_date", prompt)
        self.assertIn("2023-05-20T02:21:00Z", prompt)

    def test_read_jsonl_handles_unicode_line_separator(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            p.write_text(json.dumps({"id": "a", "text": "x\u2028y"}) + "\n"
                         + json.dumps({"id": "b", "text": "ok"}) + "\n", encoding="utf-8")
            rows = _read_jsonl(p)
        self.assertEqual([r["id"] for r in rows], ["a", "b"])
        self.assertEqual(rows[0]["text"], "x\u2028y")

    def test_lme_prepare_session_diverse_question_date(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "lme.sqlite3")
            with MemoryStore(db) as store:
                ingest_lme(store, toy_lme(), "unused")
                from memory.index import build_embeddings

                build_embeddings(store, embedder="hash")
                rows = _lme_prepare(
                    store, toy_lme(), "unused", neighbors=1, max_evidence_chars=500,
                    session_diverse=True, max_sessions=2,
                )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["question_date"], "2023-05-21T03:00:00Z")
        self.assertTrue(rows[0]["evidence"])
        self.assertIn("Business Administration", " ".join(e["text"] for e in rows[0]["evidence"]))


class MemoryAgentBenchHelperTests(unittest.TestCase):
    def test_chunk_and_split(self):
        chunks = chunk_text("Paragraph one.\n\n" + ("word " * 200), max_chars=140, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))
        fact_text = "Here is a list of facts:\n" + "\n".join(
            f"{i}. Fact number {i} is true." for i in range(12)
        )
        facts = split_facts(fact_text)
        self.assertEqual(len(facts), 12)
        self.assertTrue(facts[0].startswith("0. "))
        example_text = "\n\n".join(f"text {i}\nlabel: {i}" for i in range(12))
        examples = split_icl_examples(example_text)
        self.assertEqual(len(examples), 12)
        self.assertEqual(examples[0], "text 0\nlabel: 0")

    def test_normalization_and_scoring(self):
        self.assertEqual(normalize_answer("The  quick, brown fox!"), "quick brown fox")
        match = score_answer("France", ["France", "in France"])
        self.assertTrue(match["exact_match"])
        self.assertTrue(match["substring_exact_match"])
        self.assertAlmostEqual(match["f1"], 1.0)
        miss = score_answer("Spain", ["France"])
        self.assertFalse(miss["exact_match"])
        self.assertEqual(miss["f1"], 0.0)

    def test_recsys_parsing_and_recall(self):
        name_to_id = {"zootopia": "11", "gladiator": "22", "aliens": "33"}
        preds = _parse_recsys_predictions("1. Zootopia\n2. Gladiator extra", name_to_id)
        self.assertEqual(preds, ["11"])
        rec = _recsys_recalls(["11", "99", "22", "33", "88"],
                              ["11", "22", "33"])
        self.assertAlmostEqual(rec["recsys_recall@1"], 1 / 3)
        self.assertAlmostEqual(rec["recsys_recall@5"], 1.0)
        self.assertEqual(clean_movie_name("<http://dbpedia.org/resource/Water_(1985_film)>"),
                         "Water")

    def test_summary_scores(self):
        s = compute_summary_scores({
            "fluency": 1, "supported_keypoints": [1, 3, 5, 99],
            "supported_sentences": 6, "sentence_count": 8,
        }, 4)
        self.assertEqual(s["supported_keypoints"], [1, 3])
        self.assertEqual(s["recall"], 0.5)
        self.assertEqual(s["precision"], 0.75)
        self.assertAlmostEqual(s["f1"], 0.6)

    def test_synthetic_ingest(self):
        rows = [{
            "category": "Conflict_Resolution", "source": "factconsolidation_sh_test",
            "row_index": 0,
            "row": {"context": "Here is a list of facts:\n0. Alpha color is red.",
                    "metadata": {"source": "factconsolidation_sh_test"}},
        }]
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "mabench.sqlite3")
            with MemoryStore(db) as store:
                out = ingest_mabench(store, rows, progress=False)
            self.assertEqual(out["chunks"], 1)
            self.assertEqual(out["messages"], 1)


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
