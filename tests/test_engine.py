import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
from evaluate import chunk_document, evaluate, compare, search_only  # noqa: E402

DOCS = [
    {"title": "Refunds", "text": "Customers can request a refund within 30 days of purchase. "
     "Refunds are issued to the original payment method within five business days. "
     "Digital goods are refundable only if they have not been downloaded."},
    {"title": "Shipping", "text": "Orders ship within two business days from the Delhi warehouse. "
     "Standard delivery takes three to five days. Express delivery is available in metro cities "
     "for an additional fee of 199 rupees."},
    {"title": "Warranty", "text": "Every device includes a one year warranty covering manufacturing "
     "defects. Accidental damage is covered only under the premium protection plan. "
     "Warranty claims require the original invoice."},
]

QUERIES = [
    {"question": "How long do I have to request a refund?",
     "expected_docs": ["Refunds"], "keywords": ["30 days", "original payment"]},
    {"question": "How fast is express delivery and what does it cost?",
     "expected_docs": ["Shipping"], "keywords": ["199"]},
    {"question": "Does the warranty cover accidental damage?",
     "expected_docs": ["Warranty"], "keywords": ["premium protection"]},
]


class ChunkingTests(unittest.TestCase):
    def test_fixed_chunks_respect_size(self):
        chunks = chunk_document("word " * 500, "fixed", 200, 20)
        self.assertTrue(chunks)
        self.assertTrue(all(len(c) <= 200 for c in chunks))

    def test_sentence_chunks_keep_sentences(self):
        text = "First sentence here. Second sentence follows. Third one ends it."
        chunks = chunk_document(text, "sentence", 80, 0)
        self.assertIn("First sentence here.", " ".join(chunks))

    def test_empty_text(self):
        self.assertEqual(chunk_document("   ", "recursive", 600, 80), [])


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_perfect_on_clear_corpus(self):
        result = evaluate({"documents": DOCS, "queries": QUERIES,
                           "config": {"strategy": "recursive", "chunk_size": 600,
                                      "overlap": 80, "top_k": 3, "alpha": 0.5}})
        self.assertNotIn("error", result)
        self.assertEqual(result["metrics"]["hit_rate"], 1.0)
        self.assertEqual(result["metrics"]["mrr"], 1.0)
        self.assertEqual(result["metrics"]["keyword_coverage"], 1.0)
        self.assertEqual(result["corpus"]["documents"], 3)

    def test_unanswerable_query_scores_zero(self):
        result = evaluate({"documents": DOCS,
                           "queries": [{"question": "What is the capital of France?",
                                        "expected_docs": ["Refunds"], "keywords": ["Paris"]}],
                           "config": {"top_k": 2}})
        self.assertEqual(result["metrics"]["keyword_coverage"], 0.0)

    def test_compare_returns_deltas(self):
        result = compare({"documents": DOCS, "queries": QUERIES,
                          "config_a": {"chunk_size": 200, "top_k": 1},
                          "config_b": {"chunk_size": 600, "top_k": 3}})
        self.assertIn("deltas", result)
        self.assertGreaterEqual(result["b"]["metrics"]["hit_rate"],
                                result["a"]["metrics"]["hit_rate"])

    def test_search_only_ranks_relevant_first(self):
        result = search_only({"documents": DOCS,
                              "query": "refund to original payment method",
                              "config": {"top_k": 2}})
        self.assertEqual(result["hits"][0]["doc_title"], "Refunds")

    def test_missing_inputs_error(self):
        self.assertIn("error", evaluate({"documents": [], "queries": QUERIES}))
        self.assertIn("error", evaluate({"documents": DOCS, "queries": []}))


if __name__ == "__main__":
    unittest.main()
