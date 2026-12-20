import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.prepare_inputs import prepare_inputs
from solution.__main__ import main
from solution.config import PROJECT_ROOT, load_settings
from solution.data_loader import load_evaluation_data, load_input_tickets
from solution.evaluator import binary_f1, compute_metrics, evaluate
from solution.generator import fallback_prediction
from solution.pipeline import TicketAssistant
from solution.schemas import Prediction


def failure(ticket_id, reason="rate_limit"):
    return fallback_prediction(ticket_id, settings=load_settings(), reason=reason)


class PipelineEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_evaluation_data()

    def test_input_validation_and_unexpected_failures_return_one_prediction(self):
        assistant = TicketAssistant(retriever=Mock(), generator=Mock())
        invalid = assistant.process({"ticket_id": "T-90001"})
        self.assertEqual(invalid.ticket_id, "T-90001")
        self.assertEqual(invalid.debug["reason"], "invalid_input")
        assistant.retriever.retrieve.side_effect = RuntimeError("PRIVATE ERROR")
        result = assistant.process(self.cases[0].input)
        self.assertEqual(result.debug["reason"], "retrieval_unavailable")
        self.assertNotIn("PRIVATE ERROR", result.model_dump_json())
        assistant.retriever.retrieve.side_effect = None
        assistant.generator.generate.side_effect = RuntimeError("PRIVATE MODEL ERROR")
        result = assistant.process(self.cases[0].input)
        self.assertEqual(result.debug["reason"], "processing_failure")
        self.assertNotIn("PRIVATE MODEL ERROR", result.model_dump_json())

    def test_circuit_stops_repeated_provider_requests_but_keeps_all_tickets(self):
        retriever, generator = Mock(), Mock()
        generator.generate.side_effect = lambda ticket, *args, **kwargs: failure(ticket.ticket_id)
        assistant = TicketAssistant(retriever=retriever, generator=generator)
        results = [assistant.process(case.input) for case in self.cases]
        self.assertEqual(len(results), 20)
        self.assertEqual([r.ticket_id for r in results], [c.input.ticket_id for c in self.cases])
        self.assertEqual(generator.generate.call_count, 1)
        self.assertEqual(retriever.retrieve.call_count, 1)
        self.assertEqual(results[-1].debug["reason"], "provider_circuit_open")
        self.assertEqual(results[-1].debug["cost_status"], "no_call")

    def test_input_export_has_no_gold_and_is_reusable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inputs.jsonl"
            self.assertEqual(prepare_inputs(PROJECT_ROOT / "data/tickets/practice_tickets.json", path), 20)
            self.assertEqual(len(load_input_tickets(path)), 20)
            self.assertTrue(all("gold" not in json.loads(line) for line in path.read_text().splitlines()))

    def test_f1_special_cases(self):
        self.assertEqual(binary_f1([False], [False]), 1)
        self.assertEqual(binary_f1([True], [False]), 0)
        self.assertAlmostEqual(binary_f1([True, False], [True, True]), 2 / 3)

    def test_metrics_known_hand_calculated_failures(self):
        predictions = [failure(case.input.ticket_id) for case in self.cases]
        result = compute_metrics(self.cases, predictions, candidate_name="Test", dataset="practice_tickets.json")
        self.assertEqual(result.n_tickets, 20)
        self.assertEqual(result.metrics.solvability_accuracy, .9)
        self.assertEqual(result.metrics.clarity_f1, .4615)
        self.assertEqual(result.metrics.technical_routing_f1, 0)
        self.assertEqual(result.metrics.citation_hit_rate, 0)
        self.assertEqual(result.metrics.avg_cost_usd_per_ticket, 0)
        with self.assertRaises(ValueError):
            compute_metrics(self.cases, predictions[:-1], candidate_name="Test", dataset="test")
        with self.assertRaises(ValueError):
            compute_metrics(self.cases, list(reversed(predictions)), candidate_name="Test", dataset="test")

    def test_citation_hit_rate_excludes_empty_gold_and_needs_only_one_hit(self):
        cases = self.cases[:2] + [self.cases[-1]]
        predictions = [failure(case.input.ticket_id) for case in cases]
        predictions[0].citations = []
        from solution.schemas import Citation
        predictions[1].citations = [Citation(id=cases[1].gold.relevant_source_ids[0])]
        result = compute_metrics(cases, predictions, candidate_name="Test", dataset="test")
        self.assertEqual(result.metrics.citation_hit_rate, .5)

    def test_positive_class_definitions_rounding_and_nonzero_cost(self):
        from solution.schemas import Citation
        cases = [case.model_copy(deep=True) for case in self.cases[:2]]
        cases[0].gold = cases[0].gold.model_copy(update={"solvable_by_ai": True, "is_clear": False,
                                                       "requires_technical_team": True, "relevant_source_ids": ["A", "B"]})
        cases[1].gold = cases[1].gold.model_copy(update={"solvable_by_ai": False, "is_clear": True,
                                                       "requires_technical_team": False, "relevant_source_ids": []})
        predictions = [failure(case.input.ticket_id) for case in cases]
        predictions[0].citations = [Citation(id="A")]
        for prediction in predictions:
            prediction.telemetry.cost_usd = .333333
        metrics = compute_metrics(cases, predictions, candidate_name="Test", dataset="test").metrics
        self.assertEqual(metrics.solvability_accuracy, .5)
        self.assertEqual(metrics.clarity_f1, .6667)
        self.assertEqual(metrics.technical_routing_f1, 0)
        self.assertEqual(metrics.citation_hit_rate, 1)
        self.assertEqual(metrics.avg_cost_usd_per_ticket, .3333)

    def test_evaluate_passes_inputs_only_and_returns_complete_metrics(self):
        assistant = Mock()
        assistant.process.side_effect = lambda ticket: failure(ticket.ticket_id)
        result, predictions, diagnostics = evaluate(PROJECT_ROOT / "data/tickets/practice_tickets.json", assistant=assistant)
        self.assertEqual(len(predictions), 20)
        self.assertEqual(result.n_tickets, 20)
        self.assertEqual(diagnostics["fallback_count"], 20)
        self.assertTrue(all(not hasattr(call.args[0], "gold") for call in assistant.process.call_args_list))

    def test_predict_and_evaluate_cli_commands(self):
        assistant = Mock()
        assistant.process.side_effect = lambda ticket: failure(ticket.ticket_id)
        with tempfile.TemporaryDirectory() as directory:
            source, output, metrics = [Path(directory) / name for name in ["inputs.jsonl", "predictions.jsonl", "metrics.json"]]
            prepare_inputs(PROJECT_ROOT / "data/tickets/practice_tickets.json", source)
            with patch("solution.pipeline.TicketAssistant", return_value=assistant), redirect_stdout(io.StringIO()):
                with patch("sys.argv", ["solution", "predict", "--input", str(source), "--output", str(output)]):
                    self.assertEqual(main(), 0)
                rows = [Prediction.model_validate_json(line) for line in output.read_text().splitlines()]
                self.assertEqual(len(rows), 20)
                with patch("sys.argv", ["solution", "evaluate", "--gold", str(PROJECT_ROOT / "data/tickets/practice_tickets.json"),
                                        "--out", str(metrics)]):
                    self.assertEqual(main(), 0)
                self.assertEqual(json.loads(metrics.read_text())["n_tickets"], 20)


if __name__ == "__main__":
    unittest.main()
