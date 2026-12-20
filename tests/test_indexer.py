import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from solution.config import PROJECT_ROOT, load_settings
from solution.data_loader import load_module_notes, load_past_tickets
from solution.indexer import build_index, load_index, prepare_documents, tokenize


class TestEncoder:
    """Small normalized vectors for persistence tests, never production embeddings."""
    def encode(self, texts, **kwargs):
        vectors = np.zeros((len(texts), 4), dtype=np.float32)
        for i in range(len(texts)):
            vectors[i, i % 4] = 1
        return vectors


class IndexerTests(unittest.TestCase):
    def test_tokenization_preserves_identifiers(self):
        self.assertEqual(tokenize("(FIN-AP-217), VAL_LOCK; valuation-worker / HR_ATT_206."),
                         ["fin-ap-217", "val_lock", "valuation-worker", "hr_att_206"])

    def test_private_fixes_are_separate_and_sources_are_traceable(self):
        tickets = load_past_tickets()
        notes = load_module_notes()
        documents, private = prepare_documents(tickets, notes)
        self.assertEqual(len(private), 65)
        self.assertEqual(len({d.document_id for d in documents}), len(documents))
        self.assertEqual({d.source_id for d in documents}, set(private))
        self.assertTrue(all(not d.source_id.startswith("T-200") for d in documents))
        technical = next(t for t in tickets if t.ticket_id == "T-10002")
        doc = next(d for d in documents if d.source_id == technical.ticket_id)
        self.assertNotIn("VAL_LOCK", doc.text)
        self.assertNotIn(technical.root_cause, doc.text)
        functional = next(t for t in tickets if t.ticket_id == "T-10001")
        self.assertIn(functional.root_cause, next(d.text for d in documents if d.source_id == functional.ticket_id))
        self.assertEqual(private[technical.ticket_id]["solution"], technical.solution)
        self.assertEqual(private[technical.ticket_id]["resolution_steps"], technical.resolution_steps)
        self.assertTrue(any("Show cancelled" in d.text for d in documents))

    def test_build_reload_and_rebuild_without_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = load_settings().model_copy(update={"index_dir": Path(directory)})
            first = build_index(settings=settings, encoder=TestEncoder())
            files = {p.name: p.read_bytes() for p in Path(directory).iterdir()}
            second = build_index(settings=settings, encoder=TestEncoder())
            self.assertEqual(first, second)
            self.assertEqual(files, {p.name: p.read_bytes() for p in Path(directory).iterdir()})
            loaded = load_index(directory)
            self.assertEqual(loaded.vector_index.ntotal, first["document_count"])
            self.assertEqual(loaded.bm25.corpus_size, first["document_count"])
            scores = loaded.bm25.get_scores(tokenize("FIN-AP-217"))
            self.assertEqual(loaded.metadata["documents"][int(scores.argmax())]["source_id"], "T-10001")
            self.assertFalse(hasattr(loaded, "private_sources"))
            (Path(directory) / "bm25_corpus.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Inconsistent index"):
                load_index(directory)

    def test_invalid_embedding_leaves_previous_index_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = load_settings().model_copy(update={"index_dir": Path(directory)})
            build_index(settings=settings, encoder=TestEncoder())
            before = (Path(directory) / "metadata.json").read_bytes()

            class BrokenEncoder:
                def encode(self, texts, **kwargs):
                    return np.zeros((len(texts), 4), dtype=np.float32)

            with self.assertRaisesRegex(ValueError, "unit-normalized"):
                build_index(settings=settings, encoder=BrokenEncoder())
            self.assertEqual((Path(directory) / "metadata.json").read_bytes(), before)
            load_index(directory)

    def test_practice_file_rejected_as_knowledge_base(self):
        with self.assertRaises(ValueError):
            build_index(PROJECT_ROOT / "data/tickets/practice_tickets.json", encoder=TestEncoder())


if __name__ == "__main__":
    unittest.main()
