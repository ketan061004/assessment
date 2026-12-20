"""Assignment CLI: index, predict, evaluate and role-filtered view."""

import argparse

from pydantic import ValidationError

from .config import load_settings
from .data_loader import DataLoadError, load_evaluation_data, load_module_notes, load_past_tickets


def main() -> int:
    parser = argparse.ArgumentParser(description="AI support ticket assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-data", help="Validate configuration and datasets offline")
    index_parser = commands.add_parser("index", help="Build local FAISS and BM25 indexes")
    index_parser.add_argument("--tickets", help="Historical tickets JSON array")
    search_parser = commands.add_parser("search", help="Inspect hybrid retrieval without generating an answer")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--top-k", type=int, default=None)
    predict_parser = commands.add_parser("predict", help="Analyse tickets from JSONL; write internal predictions")
    predict_parser.add_argument("--input", required=True)
    predict_parser.add_argument("--output", required=True)
    evaluate_parser = commands.add_parser("evaluate", help="Run all gold inputs and calculate the five required metrics")
    evaluate_parser.add_argument("--gold", required=True)
    evaluate_parser.add_argument("--out", required=True)
    evaluate_parser.add_argument("--candidate-name", default="Candidate")
    evaluate_parser.add_argument("--diagnostics", help="Optional internal JSON diagnostics file")
    evaluate_parser.add_argument("--predictions-out", help="Optional confidential prediction JSONL")
    view_parser = commands.add_parser("view", help="Render only the fields allowed for a viewer")
    view_parser.add_argument("--predictions", required=True)
    view_parser.add_argument("--ticket-id", required=True)
    view_parser.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    view_parser.add_argument("--user")
    view_parser.add_argument("--assigned-to")
    args = parser.parse_args()
    # Viewing is offline and independent of model credentials/configuration.
    if args.command == "view":
        import json
        from .security import SecurityError, load_prediction_for_view, render_view
        try:
            prediction = load_prediction_for_view(args.predictions, args.ticket_id)
            result = render_view(prediction, role=args.role, user=args.user, assigned_to=args.assigned_to)
        except SecurityError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    try:
        settings = load_settings()
        if args.command == "evaluate":
            import json
            from pathlib import Path
            from .evaluator import evaluate
            from .pipeline import TicketAssistant
            output = Path(args.out)
            paths = [Path(args.gold), output] + [Path(value) for value in (args.diagnostics, args.predictions_out) if value]
            if len({path.resolve() for path in paths}) != len(paths):
                parser.error("Evaluation input and output paths must differ")
            metrics, predictions, diagnostics = evaluate(args.gold, candidate_name=args.candidate_name,
                                                         assistant=TicketAssistant(settings))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
            if args.diagnostics:
                destination = Path(args.diagnostics)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
            if args.predictions_out:
                destination = Path(args.predictions_out)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("w", encoding="utf-8") as stream:
                    for prediction in predictions:
                        stream.write(prediction.model_dump_json() + "\n")
            print(f"Evaluated {len(predictions)} tickets; wrote {output}")
            print(json.dumps(dict(fallback_count=diagnostics["fallback_count"],
                                  unknown_cost_tickets=diagnostics["unknown_cost_tickets"],
                                  successful_performance_verified=diagnostics["successful_performance_verified"])))
            return 0
        if args.command == "predict":
            import json
            from pathlib import Path
            from .generator import fallback_prediction
            from .pipeline import TicketAssistant
            from .schemas import TicketInput
            source, destination = Path(args.input), Path(args.output)
            if source.resolve() == destination.resolve():
                parser.error("Input and output paths must differ")
            assistant = TicketAssistant(settings)
            count = 0
            with source.open(encoding="utf-8-sig") as incoming, destination.open("w", encoding="utf-8") as outgoing:
                for number, line in enumerate(incoming, 1):
                    if not line.strip():
                        continue
                    value = None
                    try:
                        value = json.loads(line)
                        ticket = TicketInput.model_validate(value)
                    except (ValueError, TypeError):
                        ticket_id = value.get("ticket_id") if isinstance(value, dict) else None
                        prediction = fallback_prediction(ticket_id if isinstance(ticket_id, str) else f"invalid-line-{number}",
                                                         settings=settings, reason="invalid_input")
                    else:
                        prediction = assistant.process(ticket)
                    outgoing.write(prediction.model_dump_json() + "\n")
                    count += 1
            print(f"Wrote {count} internal predictions to {destination}")
            return 0
        if args.command == "search":
            import json
            from .retriever import HybridRetriever
            result = HybridRetriever(settings=settings).retrieve(args.query, top_k=args.top_k)
            print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "index":
            from .indexer import build_index
            metadata = build_index(args.tickets, settings=settings)
            print(f"Indexed {metadata['ticket_count']} historical tickets and "
                  f"{metadata['module_note_count']} module notes into "
                  f"{metadata['document_count']} documents ({metadata['dimension']} dimensions).")
            print(f"Saved FAISS, BM25 corpus and metadata to {settings.index_dir}")
            return 0
        past = load_past_tickets(settings.past_tickets_path)
        notes = load_module_notes(settings.module_notes_path)
        evaluation = load_evaluation_data(settings.evaluation_path)
    except DataLoadError as exc:
        parser.exit(1, f"{exc}\n")
    except ValidationError:
        parser.exit(1, "Invalid configuration; check environment variable types and ranges.\n")
    except (ValueError, OSError):
        parser.exit(1, "Command failed; check input data, paths and local setup.\n")
    print(f"Validated {len(past)} historical tickets, {len(notes)} module notes, {len(evaluation)} evaluation cases.")
    print("Evaluation cases were loaded separately from knowledge-base sources.")
    print("LLM credentials and API access were not tested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
