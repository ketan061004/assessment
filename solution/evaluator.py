"""Assignment metrics from real predictions, with separate operational diagnostics."""

from pathlib import Path

from .data_loader import load_evaluation_data
from .pipeline import TicketAssistant
from .schemas import SubmissionMetrics
from .telemetry import summarize_performance


def analyze_predictions(cases, predictions) -> dict:
    """Per-ticket diagnostics; never supplies gold labels to the prediction path."""
    failures = []
    for case, prediction in zip(cases, predictions):
        gold = case.gold
        predicted_sources = {citation.id for citation in prediction.citations}
        failures.append(dict(
            ticket_id=case.input.ticket_id,
            expected=dict(module=gold.module, requires_technical_team=gold.requires_technical_team,
                          is_clear=gold.is_clear, solvable_by_ai=gold.solvable_by_ai,
                          relevant_source_ids=gold.relevant_source_ids),
            predicted=dict(module=prediction.classification.module,
                           requires_technical_team=prediction.requires_technical_team,
                           is_clear=prediction.clarity.is_clear,
                           solvable_by_ai=prediction.solvable_by_ai.value,
                           citation_ids=sorted(predicted_sources), latency_ms=prediction.telemetry.latency_ms),
            module_incorrect=prediction.classification.module != gold.module,
            technical_routing_incorrect=prediction.requires_technical_team != gold.requires_technical_team,
            solvability_incorrect=prediction.solvable_by_ai.value != gold.solvable_by_ai,
            clarity_incorrect=prediction.clarity.is_clear != gold.is_clear,
            unclear_treated_as_clear=not gold.is_clear and prediction.clarity.is_clear,
            citation_miss=bool(gold.relevant_source_ids) and not bool(predicted_sources & set(gold.relevant_source_ids)),
            unexpected_citation_ids=sorted(predicted_sources - set(gold.relevant_source_ids)),
            unsupported_solution_candidate=bool(prediction.solution and prediction.confidence > 0 and not gold.relevant_source_ids),
            slow=prediction.telemetry.latency_ms > 15000,
            fallback=bool(prediction.debug.get("fallback")), fallback_reason=prediction.debug.get("reason"),
        ))
    flags = ["module_incorrect", "technical_routing_incorrect", "solvability_incorrect", "clarity_incorrect",
             "unclear_treated_as_clear", "citation_miss", "unsupported_solution_candidate", "slow", "fallback"]
    return dict(counts={flag: sum(row[flag] for row in failures) for flag in flags}, tickets=failures,
                note="Unexpected citations and unsupported solutions are review flags, not automated proof of incorrectness.")


def binary_f1(expected: list[bool], predicted: list[bool]) -> float:
    if len(expected) != len(predicted):
        raise ValueError("Label counts differ")
    tp = sum(a and b for a, b in zip(expected, predicted))
    fp = sum(not a and b for a, b in zip(expected, predicted))
    fn = sum(a and not b for a, b in zip(expected, predicted))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 1.0


def compute_metrics(cases, predictions, *, candidate_name: str, dataset: str) -> SubmissionMetrics:
    cases, predictions = list(cases), list(predictions)
    if not cases or len(cases) != len(predictions):
        raise ValueError("Evaluation needs one prediction per gold input")
    expected_ids = [case.input.ticket_id for case in cases]
    actual_ids = [prediction.ticket_id for prediction in predictions]
    if expected_ids != actual_ids or len(set(actual_ids)) != len(actual_ids):
        raise ValueError("Evaluation prediction IDs must match the gold inputs exactly")
    n = len(cases)
    eligible = [(case, prediction) for case, prediction in zip(cases, predictions) if case.gold.relevant_source_ids]
    hits = sum(bool(set(case.gold.relevant_source_ids) & {citation.id for citation in prediction.citations})
               for case, prediction in eligible)
    values = dict(
        solvability_accuracy=sum(case.gold.solvable_by_ai == prediction.solvable_by_ai.value
                                  for case, prediction in zip(cases, predictions)) / n,
        clarity_f1=binary_f1([not case.gold.is_clear for case in cases],
                            [not prediction.clarity.is_clear for prediction in predictions]),
        technical_routing_f1=binary_f1([case.gold.requires_technical_team for case in cases],
                                      [prediction.requires_technical_team for prediction in predictions]),
        citation_hit_rate=hits / len(eligible) if eligible else 0.0,
        avg_cost_usd_per_ticket=sum(prediction.telemetry.cost_usd for prediction in predictions) / n,
    )
    return SubmissionMetrics(schema_version="1.0", candidate_name=candidate_name, dataset=dataset,
                             n_tickets=n, metrics={name: round(value, 4) for name, value in values.items()})


def evaluate(gold_path, *, candidate_name="Candidate", assistant=None):
    cases = load_evaluation_data(gold_path)
    assistant = assistant if assistant is not None else TicketAssistant()
    # Only inputs cross the pipeline boundary. Labels are used after prediction.
    predictions = [assistant.process(case.input) for case in cases]
    metrics = compute_metrics(cases, predictions, candidate_name=candidate_name, dataset=Path(gold_path).name)
    diagnostics = summarize_performance(predictions, expected_count=len(cases))
    diagnostics["error_analysis"] = analyze_predictions(cases, predictions)
    return metrics, predictions, diagnostics
