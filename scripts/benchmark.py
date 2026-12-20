"""Measure real end-to-end practice latency, never treating fallbacks as success."""

import argparse
import json
import os
import platform
from pathlib import Path

from solution.config import load_settings
from solution.data_loader import load_evaluation_data
from solution.pipeline import TicketAssistant
from solution.telemetry import summarize_performance


def run_benchmark(cases, assistant, *, predictions_path: Path):
    records = []
    stopped_reason = None
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as stream:
        for case in cases:
            prediction = assistant.process(case.input)  # gold labels never enter the pipeline
            stream.write(prediction.model_dump_json() + "\n")
            stream.flush()
            records.append(prediction)
            reason = prediction.debug.get("reason")
            print(f"Processed {len(records)}/{len(cases)}; latency={prediction.telemetry.latency_ms:.1f}ms; "
                  f"fallback={bool(prediction.debug.get('fallback'))}", flush=True)
            if prediction.debug.get("fallback") and reason in {
                "rate_limit", "authentication_error", "configuration_error", "connection_error", "retrieval_unavailable"
            }:
                stopped_reason = reason
                break
    summary = summarize_performance(records, expected_count=len(cases))
    summary["stopped_reason"] = stopped_reason
    summary["environment"] = dict(python=platform.python_version(), platform=platform.platform(),
                                  processor=platform.processor(), logical_cpus=os.cpu_count(),
                                  model=assistant.settings.openai_model, mode="sequential",
                                  cold_start_included=True, model_reused_between_tickets=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Live API benchmark; may incur API charges")
    parser.add_argument("--gold", default="data/tickets/practice_tickets.json")
    parser.add_argument("--out", default=".cache/phase8/performance.json")
    parser.add_argument("--predictions", default=".cache/phase8/benchmark.predictions.jsonl")
    args = parser.parse_args()
    settings = load_settings()
    cases = load_evaluation_data(args.gold)
    output, predictions = Path(args.out), Path(args.predictions)
    if len({output.resolve(), predictions.resolve(), Path(args.gold).resolve()}) != 3:
        parser.error("Dataset, summary and prediction paths must differ")
    summary = run_benchmark(cases, TicketAssistant(settings), predictions_path=predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["successful_performance_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
