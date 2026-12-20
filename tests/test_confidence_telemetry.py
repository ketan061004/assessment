import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from solution.confidence import calculate_confidence
from solution.config import PROJECT_ROOT, load_settings
from solution.pipeline import TicketAssistant
from solution.retriever import RetrievedSource
from solution.schemas import Prediction, TicketInput
from solution.telemetry import (LLMResponse, build_telemetry, cost_status, elapsed_ms,
                                estimate_cost, summarize_performance)


def hit(source="T-10001", *, code=True, relevance=.8):
    return RetrievedSource(source, "ticket", source, "Closed accounting month", .03, .8, 3,
                           .8, relevance, ["fin-ap-217"] if code else [], False, True)


def prediction(latency=1000, fallback=False, known=True):
    data = json.loads((PROJECT_ROOT / "examples/prediction.example.json").read_text())
    data["telemetry"].update(latency_ms=latency, cost_usd=.01)
    data["debug"] = dict(fallback=fallback, cost_status="estimated_from_reported_usage" if known else "unknown")
    return Prediction.model_validate(data)


class ConfidenceTests(unittest.TestCase):
    def test_weighted_components(self):
        result = calculate_confidence("Bill FIN-AP-217", [hit(), hit("T-10002")], is_clear=True)
        self.assertAlmostEqual(result.score, .92)
        self.assertEqual(result.components["source_agreement"], 1)
        self.assertEqual(result.weights["error_code_match"], .25)

    def test_no_code_and_single_source_redistribute_weights(self):
        result = calculate_confidence("Bill dated in closed month", [hit(code=False)], is_clear=True)
        self.assertIsNone(result.components["error_code_match"])
        self.assertIsNone(result.components["source_agreement"])
        self.assertAlmostEqual(sum(result.weights.values()), 1)
        self.assertAlmostEqual(result.score, .866667)

    def test_unclear_missing_evidence_and_unknown_codes(self):
        self.assertLessEqual(calculate_confidence("Bill FIN-AP-217", [hit()], is_clear=False).score, .4)
        self.assertEqual(calculate_confidence("Bill", [], is_clear=True).score, 0)
        self.assertEqual(calculate_confidence("Bill", [hit()], is_clear=True, evidence_sufficient=False).score, 0)
        self.assertEqual(calculate_confidence("Bill", [hit()], is_clear=True, in_scope=False).score, 0)
        self.assertLessEqual(calculate_confidence("ZZZ-999-123", [hit()], is_clear=True).score, .55)

    def test_duplicates_do_not_corroborate_and_alternative_causes_reduce_score(self):
        duplicate = calculate_confidence("Bill FIN-AP-217", [hit(), hit()], is_clear=True)
        self.assertIsNone(duplicate.components["source_agreement"])
        private = {"T-10001": dict(root_cause="Old password", resolved_by_role="support"),
                   "T-10002": dict(root_cause="Stopped server", resolved_by_role="developer")}
        result = calculate_confidence("Bill FIN-AP-217", [hit(), hit("T-10002")],
                                      is_clear=True, private_sources=private)
        self.assertEqual(result.components["source_agreement"], 0)
        self.assertAlmostEqual(result.score, .77)

    def test_invalid_retrieval_scores_rejected(self):
        for value in [-1, 2, float("nan")]:
            with self.assertRaises(ValueError):
                calculate_confidence("Bill", [hit(relevance=value)], is_clear=True)


class TelemetryTests(unittest.TestCase):
    def test_monotonic_timer_and_reported_usage(self):
        settings = load_settings().model_copy(update={"openai_model": "gpt-6.3-astra"})
        with patch("solution.telemetry.perf_counter", return_value=10.25):
            result = build_telemetry(settings, 10, LLMResponse("", 100, 50))
        self.assertEqual(result["latency_ms"], 250)
        self.assertEqual(result["input_tokens"], 100)
        self.assertAlmostEqual(result["cost_usd"], .0028)

    def test_usage_validation_and_unknown_pricing(self):
        for kwargs in [dict(input_tokens=-1), dict(output_tokens=True), dict(input_tokens=1, cached_tokens=2)]:
            with self.assertRaises(ValueError):
                LLMResponse("", **kwargs)
        settings = load_settings().model_copy(update={"openai_model": "unknown-model"})
        receipt = LLMResponse("", 100, 20)
        self.assertEqual(cost_status(receipt, settings), "unknown_pricing")
        self.assertEqual(build_telemetry(settings, 0, receipt)["cost_usd"], 0)
        self.assertEqual(cost_status(None, settings), "unknown")
        self.assertEqual(cost_status(None, settings, no_call=True), "no_call")

    def test_19_of_20_boundary_and_nearest_rank_p95(self):
        records = [prediction(15000) for _ in range(19)] + [prediction(16000)]
        result = summarize_performance(records, expected_count=20)
        self.assertEqual(result["required_within_target"], 19)
        self.assertTrue(result["successful_performance_verified"])
        self.assertEqual(result["p95_latency_ms"], 15000)
        records[0].telemetry.latency_ms = 15001
        self.assertFalse(summarize_performance(records)["latency_target_met"])

    def test_incomplete_and_fallback_runs_cannot_verify_success(self):
        result = summarize_performance([prediction(1)], expected_count=20)
        self.assertFalse(result["complete_dataset"])
        self.assertFalse(result["latency_target_met"])
        result = summarize_performance([prediction(1, fallback=True) for _ in range(20)])
        self.assertTrue(result["latency_target_met"])
        self.assertFalse(result["successful_performance_verified"])
        self.assertEqual(result["fallback_count"], 20)
        self.assertFalse(summarize_performance([])["successful_performance_verified"])

    def test_unknown_cost_is_not_reported_as_free(self):
        result = summarize_performance([prediction(known=False)])
        self.assertIsNone(result["total_cost_usd"])
        self.assertEqual(result["unknown_cost_tickets"], 1)

    def test_pipeline_stamps_time_after_generation(self):
        retriever, generator = Mock(), Mock()
        generator.generate.return_value = prediction(1)
        assistant = TicketAssistant(retriever=retriever, generator=generator)
        with patch("solution.pipeline.perf_counter", return_value=100), \
                patch("solution.telemetry.perf_counter", return_value=101):
            result = assistant.process(TicketInput(ticket_id="T-90001", created_at="2026-12-20T10:00:00Z",
                                                   client_id="C-TEST", subject="Bill", description="Bill cannot post"))
        self.assertEqual(result.telemetry.latency_ms, 1000)

    def test_benchmark_stops_on_provider_block_without_using_gold(self):
        from scripts.benchmark import run_benchmark
        blocked = prediction(5, fallback=True, known=False)
        blocked.debug["reason"] = "rate_limit"
        assistant = Mock()
        assistant.settings = load_settings()
        assistant.process.return_value = blocked
        cases = [SimpleNamespace(input=object(), gold="DO NOT USE") for _ in range(20)]
        with tempfile.TemporaryDirectory() as directory:
            summary = run_benchmark(cases, assistant, predictions_path=Path(directory) / "private.jsonl")
        self.assertEqual(assistant.process.call_count, 1)
        self.assertEqual(summary["processed_tickets"], 1)
        self.assertEqual(summary["stopped_reason"], "rate_limit")
        self.assertFalse(summary["successful_performance_verified"])


if __name__ == "__main__":
    unittest.main()
