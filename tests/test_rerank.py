"""Offline checks for the ranker, selection policy and answer scoring."""

import unittest
from unittest.mock import Mock

from features import Pool
from rerank import initial_pair, load_weights, parse_selection, predict
from run import metrics

DOCS = [
    ("Orchid", "Orchid was written by Lina Hart."),
    ("Lina Hart", "Lina Hart was born in Delft."),
    ("Jon Reed", "Jon Reed was born in York."),
    ("Iris", "Iris was written by Jon Reed."),
]
WEIGHTS = load_weights()


class RerankingTests(unittest.TestCase):
    def test_retain_at_threshold(self):
        pool = Pool("Where was the author of Orchid born?", DOCS)
        pair, confidence = initial_pair(pool, WEIGHTS)
        self.assertEqual(pair, (0, 1))
        self.assertAlmostEqual(confidence, 0.9997972497482142)
        ask = Mock(return_value=(" Delft\n", 80))
        result = predict(pool, WEIGHTS, ask, threshold=confidence)
        self.assertEqual(result["selection_calls"], 0)
        self.assertEqual(result["answer"], "Delft")
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(ask.call_args.args[1], 32)

    def test_reselection_and_reader_order(self):
        pool = Pool("Where was the author born?", DOCS)
        ask = Mock(side_effect=[("[2] [1]", 140), ("York", 75)])
        result = predict(pool, WEIGHTS, ask)
        self.assertEqual(result["initial"], [2, 3])
        self.assertAlmostEqual(result["confidence"], 0.495070340852155)
        self.assertEqual(result["selected"], [1, 2])
        self.assertEqual(result["tokens"], 215)
        select, read = ask.call_args_list
        self.assertEqual(select.args[1], 24)
        self.assertIn("[4] Orchid", select.args[0])
        self.assertIn("[1] Lina Hart", read.args[0])
        self.assertIn("[2] Jon Reed", read.args[0])
        self.assertNotIn("Orchid", read.args[0])

    def test_tie_break_is_invariant_to_input_order(self):
        def choose(docs):
            pool = Pool("Who?", docs)
            result = predict(pool, WEIGHTS, None, method="pair-logit", select_only=True)
            return [docs[i] for i in result["selected"]]

        docs = [("Alpha", ""), ("Beta", ""), ("Gamma", "")]
        self.assertEqual(choose(docs), choose(docs[::-1]))

    def test_parser(self):
        order = [1, 2, 3, 0]
        self.assertEqual(parse_selection("[3] [3] [0] 4", order), [3, 1])
        self.assertEqual(parse_selection("4 > 2", order), [0, 2])
        self.assertEqual(parse_selection("[99]", order), [1, 2])

    def test_answer_and_evidence_are_scored_separately(self):
        scores = metrics(
            {"answers": ["Delft"], "support": [0, 1]}, {"answer": "Delft.", "selected": [1, 2]}
        )
        self.assertEqual(scores, {"complete": 0, "recall": 0.5, "em": 1, "f1": 1.0})
