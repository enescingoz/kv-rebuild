"""Only subjects may go to the reranker. The evidence reader supplies the value."""

import unittest
from unittest.mock import Mock

import numpy as np

from ranked_roles import RankedRoles, responsibility

from .test_event_memory import journal


class RankingTests(unittest.TestCase):
    def test_do_not_parse_words_inside_the_responsibility_as_operators(self):
        self.assertEqual(
            responsibility("Who oversees deciding where to camp?"),
            ("lead", "deciding where to camp"),
        )
        self.assertEqual(
            responsibility("Who acts as second in command on exercise before meals?"),
            ("deputy", "exercise before meals"),
        )
        for question in [
            "Who is on call for camping?",
            "Where is the team based?",
            "Who previously managed farming?",
            "Who never handles sales?",
        ]:
            self.assertIsNone(responsibility(question))

    def test_ranker_sees_no_names_or_locations_and_cannot_generate_values(self):
        memory, spans, _ = journal("Mae manages trees.", "Joe manages flowers.")
        # Stand-in encoder gives equal scores. The second model is decisive.
        rank = Mock(return_value=np.array([-2.0, 2.0]))
        result = RankedRoles(memory, rank).ask("Who oversees gardening?")
        rank.assert_called_once_with("gardening", ["trees", "flowers"])
        self.assertEqual((result.answer, result.evidence), ("Joe", (spans[1],)))
        rank.return_value = np.zeros(2)
        self.assertEqual(
            RankedRoles(memory, rank).ask("Who leads gardening?").answer, "Unknown"
        )

    def test_no_reranking_for_missing_role_of_known_subject(self):
        memory, _, _ = journal("Mae manages trees.", "Joe is the deputy for flowers.")
        rank = Mock()
        adapter = RankedRoles(memory, rank)
        self.assertEqual(adapter.ask("Who is the deputy for trees?").answer, "Unknown")
        self.assertEqual(adapter.ask("Who oversees trees?").answer, "Mae")
        rank.assert_not_called()

    def test_no_match_and_no_invalid_score(self):
        memory, _, _ = journal("Mae manages roads.", "Joe manages trees.")
        rank = Mock(return_value=np.array([float("nan"), 2]))
        with self.assertRaisesRegex(ValueError, "Invalid relevance"):
            RankedRoles(memory, rank).ask("Who oversees highways?")
        memory, _, _ = journal("Mae manages roads.")
        rank.reset_mock()
        self.assertEqual(
            RankedRoles(memory, rank).ask("Who manages camping?").answer, "Unknown"
        )
        rank.assert_not_called()


class TopicScoringTests(unittest.TestCase):
    def test_bidirectional_preserves_candidate_alignment(self):
        from ranked_roles import TopicRanker

        scorer = TopicRanker.__new__(TopicRanker)
        scorer._scores = Mock(side_effect=[np.array([3, 1]), np.array([0, 6])])
        scores = scorer.bidirectional("fresh food", ["produce", "ore"])
        self.assertEqual(scores.tolist(), [3, 7])
        forward, reverse = [item.args[0] for item in scorer._scores.call_args_list]
        for i, topic in enumerate(("produce", "ore")):
            self.assertIn(f"<Query>: fresh food\n<Document>: {topic}", forward[i])
            self.assertIn(f"<Query>: {topic}\n<Document>: fresh food", reverse[i])
