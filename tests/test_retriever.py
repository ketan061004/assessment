import unittest

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from solution.config import load_settings
from solution.indexer import KnowledgeIndex, tokenize
from solution.retriever import HybridRetriever, prepare_query, reciprocal_rank_fusion


class Encoder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.array([[1, 0, 0]], dtype=np.float32)


def fixture():
    docs = [
        dict(document_id="T-10001", source_id="T-10001", source_type="ticket",
             text="Bill cannot post in closed month. FIN-AP-217"),
        dict(document_id="MOD-FINANCE:0", source_id="MOD-FINANCE", source_type="module_note",
             text="Supplier bill date in a closed month needs approval before post"),
        dict(document_id="MOD-FINANCE:1", source_id="MOD-FINANCE", source_type="module_note",
             text="Bill posting requires the controller approval for a closed month"),
        dict(document_id="T-10002", source_id="T-10002", source_type="ticket",
             text="Stock valuation stuck INV-VAL-900 VAL_LOCK"),
        dict(document_id="T-10003", source_id="T-10003", source_type="ticket",
             text="Employee payslip missing published month"),
        dict(document_id="T-10004", source_id="T-10004", source_type="ticket",
             text="New dashboard project quotation"),
    ]
    vectors = np.array([[1, 0, 0], [.9, .1, 0], [.8, .2, 0], [0, 1, 0],
                        [0, 0, 1], [.1, 0, .9]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(3)
    index.add(vectors)
    corpus = [tokenize(doc["text"]) for doc in docs]
    settings = load_settings()
    return HybridRetriever(settings=settings, encoder=Encoder(), knowledge_index=KnowledgeIndex(
        index, BM25Okapi(corpus), dict(documents=docs, dimension=3,
                                     embedding_model=settings.local_embedding_model), corpus))


class RetrieverTests(unittest.TestCase):
    def test_query_uses_only_relevant_fields(self):
        self.assertEqual(prepare_query(dict(subject="  Bill ", description="cannot post",
                                            attachments_text="FIN-AP-217", module="wrong",
                                            solution="PRIVATE")), "Bill cannot post FIN-AP-217")
        self.assertEqual(prepare_query(dict(subject=None, description=None)), "")
        with self.assertRaises(ValueError):
            prepare_query(dict(description=123))

    def test_rrf_uses_one_based_distinct_source_ranks(self):
        fused = reciprocal_rank_fusion([["a", "a", "b"], ["b", "a"]])
        self.assertAlmostEqual(fused["a"], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(fused["b"], fused["a"])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([], 0)

    def test_error_code_and_semantic_keyword_channels(self):
        result = fixture().retrieve("Unable to post bill FIN-AP-217")
        self.assertFalse(result.weak)
        first = result.sources[0]
        self.assertEqual(first.source_id, "T-10001")
        self.assertEqual(first.exact_identifiers, ["fin-ap-217"])
        self.assertGreater(first.semantic_score, .99)
        self.assertGreater(first.keyword_score, 0)
        self.assertNotIn("solution", result.as_dict()["sources"][0])

    def test_exact_configuration_match_can_override_semantic_disagreement(self):
        result = fixture().retrieve("VAL_LOCK")
        self.assertEqual(result.sources[0].source_id, "T-10002")
        self.assertEqual(result.sources[0].exact_identifiers, ["val_lock"])

    def test_duplicate_note_passages_return_one_source(self):
        result = fixture().retrieve("bill post closed month approval")
        ids = [hit.source_id for hit in result.sources]
        self.assertEqual(len(ids), len(set(ids)))
        note = next(hit for hit in result.sources if hit.source_id == "MOD-FINANCE")
        self.assertEqual(len(note.passages), 2)

    def test_weak_query_skips_encoder(self):
        retriever = fixture()
        for query in ["", "not working please help", "report is wrong", "???"]:
            self.assertTrue(retriever.retrieve(query).weak)
            self.assertEqual(retriever.retrieve(query).sources, [])
        self.assertEqual(retriever.encoder.calls, 0)

    def test_high_semantic_score_without_lexical_support_abstains(self):
        result = fixture().retrieve("quantum banana spaceship")
        self.assertTrue(result.weak)
        self.assertEqual(result.sources, [])
        self.assertTrue(result.candidates)
        self.assertTrue(all(not hit.relevant for hit in result.candidates))

    def test_wrong_portal_module_cannot_create_relevance(self):
        retriever = fixture()
        result = retriever.retrieve(dict(description="quantum banana spaceship", module="finance"))
        self.assertTrue(result.weak)
        result = retriever.retrieve(dict(description="Bill cannot post FIN-AP-217", module="hr_payroll"))
        self.assertEqual(result.sources[0].source_id, "T-10001")

    def test_unknown_identifier_and_limits(self):
        result = fixture().retrieve("ZZZ-999-123")
        self.assertTrue(result.weak)
        self.assertTrue(any("identifiers" in reason for reason in result.reasons))
        self.assertLessEqual(len(fixture().retrieve("bill post closed month", top_k=1).sources), 1)
        for value in [0, 21, True]:
            with self.assertRaises(ValueError):
                fixture().retrieve("bill", top_k=value)

    def test_model_and_vector_compatibility(self):
        retriever = fixture()
        retriever.index.metadata["embedding_model"] = "different-model"
        with self.assertRaisesRegex(ValueError, "Embedding model differs"):
            HybridRetriever(settings=retriever.settings, knowledge_index=retriever.index, encoder=Encoder())

        class BrokenEncoder:
            def encode(self, texts, **kwargs):
                return np.zeros((1, 2), dtype=np.float32)

        retriever.encoder = BrokenEncoder()
        with self.assertRaisesRegex(ValueError, "embedding"):
            retriever.retrieve("Bill post")

    def test_query_cache_reuses_only_embedding_and_preserves_results(self):
        retriever = fixture()
        first = retriever.retrieve("Bill post closed month")
        second = retriever.retrieve("Bill post closed month")
        self.assertEqual(first.as_dict(), second.as_dict())
        self.assertEqual(retriever.encoder.calls, 1)
        self.assertEqual(retriever.cache_hits, 1)
        self.assertEqual(retriever.cache_misses, 1)

    def test_long_query_can_match_a_short_relevant_passage(self):
        result = fixture().retrieve("bill closed month alpha beta gamma delta epsilon zeta theta kappa lambda mu nu xi")
        self.assertTrue(any(source.source_id == "T-10001" for source in result.sources))

    def test_query_cache_is_bounded_and_can_be_disabled(self):
        retriever = fixture()
        retriever.settings = retriever.settings.model_copy(update={"retrieval_query_cache_size": 1})
        for query in ["Bill post closed month", "VAL_LOCK", "Bill post closed month"]:
            retriever.retrieve(query)
        self.assertEqual(retriever.encoder.calls, 3)
        self.assertEqual(len(retriever._query_vectors), 1)
        retriever = fixture()
        retriever.settings = retriever.settings.model_copy(update={"retrieval_query_cache_size": 0})
        retriever.retrieve("Bill post closed month")
        retriever.retrieve("Bill post closed month")
        self.assertEqual(retriever.encoder.calls, 2)
        self.assertFalse(retriever._query_vectors)


if __name__ == "__main__":
    unittest.main()
