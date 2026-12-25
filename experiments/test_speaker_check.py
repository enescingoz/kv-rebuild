import unittest

from speaker_check import cited_turns, screen, wrong_speaker


class SpeakerTests(unittest.TestCase):
    def test_name_is_a_word_and_not_a_prefix(self):
        people = ("Jo", "Joel")
        turns = [{"speaker": "Joel", "text": "I went jogging."}]
        self.assertTrue(wrong_speaker("What is Jo's sport?", people, turns))
        self.assertFalse(wrong_speaker("What about Joel?", people, turns))
        self.assertFalse(wrong_speaker("What did Jo and Joel do?", people, turns))
        self.assertFalse(wrong_speaker("What day was it?", people, turns))
        turns[0]["text"] = "I saw JO working on a painting."
        self.assertFalse(wrong_speaker("What did Jo paint?", people, turns))

    def test_absence_and_speaker_are_independent(self):
        question = "How many toy trains does Sam have?"
        people = ("Lee", "Sam")
        a = {"speaker": "Sam", "text": "I collect toy trains."}
        b = {"speaker": "Lee", "text": "I have no toy trains."}
        self.assertEqual(
            screen(question, people, [a], "0"),
            {"speaker": False, "absence": True, "joint": True},
        )
        self.assertEqual(
            screen(question, people, [b], "0"),
            {"speaker": True, "absence": False, "joint": True},
        )
        self.assertTrue(screen(question, people, [a, b], "0")["joint"])
        self.assertFalse(
            screen(question, people, [dict(b, speaker="Sam")], "0")["joint"]
        )
        with self.assertRaises(ValueError):
            screen(question, people, [dict(b, speaker="Eve")], "0")

    def test_cannot_use_unretrieved_turns(self):
        data = {"session_1": [{"speaker": "Max", "text": "My bike is red."}]}
        row = {"hits": [0], "status": "answered", "cited": [[0, 0]]}
        self.assertEqual(cited_turns(data, row), data["session_1"])
        for refs in ([], [[0, -1]], [[1, 0]]):
            with self.assertRaises(ValueError):
                cited_turns(data, {**row, "cited": refs})
