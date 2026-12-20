import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from solution.config import PROJECT_ROOT, load_settings
from solution.data_loader import (
    DataLoadError, load_evaluation_data, load_input_tickets,
    load_module_notes, load_past_tickets,
)
from solution.schemas import Citation, Prediction, SubmissionMetrics, TicketInput


def ticket():
    return dict(ticket_id="T-12345", created_at="2026-11-01T10:00:00Z",
                client_id="C-001", subject="Help", description="Please investigate")


class FoundationTests(unittest.TestCase):
    def test_supplied_datasets_and_separation(self):
        past = load_past_tickets()
        notes = load_module_notes()
        evaluation = load_evaluation_data()
        self.assertEqual((len(past), len(notes), len(evaluation)), (60, 5, 20))
        self.assertFalse({t.ticket_id for t in past} & {t.input.ticket_id for t in evaluation})
        self.assertEqual({n.id for n in notes}, {
            "MOD-FINANCE", "MOD-INVENTORY", "MOD-SALES", "MOD-PROCUREMENT", "MOD-HR_PAYROLL"})
        self.assertTrue(all(n.text.strip() for n in notes))

    def test_input_validation(self):
        TicketInput.model_validate(ticket())
        for change in [dict(ticket_id="bad"), dict(created_at="2026-11-01"),
                       dict(created_at="2026-11-01T10:00:00"), dict(priority="urgent"),
                       dict(priority=None), dict(subject=12), dict(unexpected=True)]:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                TicketInput.model_validate(ticket() | change)
        self.assertEqual(TicketInput.model_validate(ticket() | {"module": "wrong label"}).module, "wrong label")

    def test_optional_nonnullable_fields_roundtrip(self):
        incoming = TicketInput.model_validate(ticket())
        self.assertNotIn("priority", incoming.model_dump())
        TicketInput.model_validate_json(incoming.model_dump_json())
        citation = Citation(id="T-10001")
        self.assertNotIn("source_type", citation.model_dump())
        self.assertNotIn("relevance", citation.model_dump())
        Citation.model_validate_json(citation.model_dump_json())
        with self.assertRaises(ValidationError):
            Citation(id="T-10001", relevance=None)

    def test_environment_precedence_and_root_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = root / ".env"
            env.write_text("OPENAI_API_KEY=private-test-key\nOPENAI_MODEL=file-model\nRETRIEVAL_TOP_K=3\n", encoding="utf-8")
            with patch.dict(os.environ, {"OPENAI_MODEL": "process-model"}, clear=True):
                settings = load_settings(project_root=root)
                settings.require_llm()
                self.assertEqual(settings.openai_model, "process-model")
                self.assertEqual(settings.retrieval_top_k, 3)
                self.assertEqual(settings.past_tickets_path, (root / "data/tickets/past_tickets.json").resolve())
                self.assertNotIn("private-test-key", repr(settings))
                self.assertNotIn("private-test-key", settings.model_dump_json())
                self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_configuration_validation_and_offline_use(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            settings = load_settings(project_root=root)
            with self.assertRaises(ValueError):
                settings.require_llm()
            self.assertFalse(settings.index_dir.exists())
            for key, value in [("RETRIEVAL_TOP_K", "0"), ("RETRIEVAL_MIN_SCORE", "2"),
                               ("LLM_TIMEOUT_SECONDS", "0"), ("LLM_MAX_RETRIES", "-1")]:
                with patch.dict(os.environ, {key: value}), self.assertRaises(ValidationError):
                    load_settings(project_root=root)

    def test_jsonl_loading_and_diagnostic_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text('\ufeff' + json.dumps(ticket()) + '\n\n', encoding="utf-8")
            self.assertEqual(len(load_input_tickets(path)), 1)
            path.write_text(json.dumps(ticket()) + '\n{"description":"PRIVATE_CONTENT"}', encoding="utf-8")
            with self.assertRaises(DataLoadError) as caught:
                load_input_tickets(path)
            self.assertIn("line 2", str(caught.exception))
            self.assertNotIn("PRIVATE_CONTENT", str(caught.exception))
            path.write_text("{invalid", encoding="utf-8")
            with self.assertRaisesRegex(DataLoadError, "line 1"):
                load_input_tickets(path)

    def test_duplicate_ids_and_wrong_dataset_type(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text((json.dumps(ticket()) + '\n') * 2, encoding="utf-8")
            with self.assertRaisesRegex(DataLoadError, "Duplicate"):
                load_input_tickets(path)
            path.write_text(json.dumps([{"input": ticket(), "gold": {}}]), encoding="utf-8")
            with self.assertRaises(DataLoadError):
                load_past_tickets(path)
            path.write_text('{}', encoding="utf-8")
            with self.assertRaisesRegex(DataLoadError, "array"):
                load_evaluation_data(path)

    def test_missing_and_empty_notes(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(DataLoadError):
                load_module_notes(directory)
            (Path(directory) / "finance.txt").write_text(" ", encoding="utf-8")
            with self.assertRaisesRegex(DataLoadError, "Empty"):
                load_module_notes(directory)

    def test_example_contracts(self):
        prediction = json.loads((PROJECT_ROOT / "examples/prediction.example.json").read_text())
        Prediction.model_validate(prediction)
        metrics = json.loads((PROJECT_ROOT / "submission_templates/metrics.example.json").read_text())
        SubmissionMetrics.model_validate(metrics)

    def test_prediction_semantics_and_bounds(self):
        example = json.loads((PROJECT_ROOT / "examples/prediction.example.json").read_text())
        changes = [dict(confidence=1.1), dict(confidence=float("nan")),
                   dict(solution=None), dict(visibility="direct"),
                   dict(requires_technical_team=False),
                   dict(clarity=dict(is_clear=False, missing_information=[], suggested_rewrite=None)),
                   dict(classification=dict(module="unknown"))]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                Prediction.model_validate(copy.deepcopy(example) | change)


if __name__ == "__main__":
    unittest.main()
