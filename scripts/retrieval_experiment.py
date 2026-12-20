"""Measure retrieval-only cache effects without API calls or answer hardcoding."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from solution.config import load_settings
from solution.data_loader import load_evaluation_data
from solution.indexer import create_embedding_model, load_index
from solution.retriever import HybridRetriever


def measure(retriever, cases):
    elapsed, results = [], []
    for case in cases:
        started = perf_counter()
        result = retriever.retrieve(case.input)
        elapsed.append((perf_counter() - started) * 1000)
        results.append(result)
    return dict(total_ms=sum(elapsed), median_ms=median(elapsed), per_ticket_ms=elapsed), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/tickets/practice_tickets.json")
    parser.add_argument("--out", default=".cache/phase10/retrieval_experiment.json")
    args = parser.parse_args()
    settings = load_settings()
    cases = load_evaluation_data(args.gold)
    model = create_embedding_model(settings)
    index = load_index(settings.index_dir)
    baseline = HybridRetriever(settings=settings.model_copy(update={"retrieval_query_cache_size": 0}),
                               knowledge_index=index, encoder=model)
    optimized = HybridRetriever(settings=settings.model_copy(update={"retrieval_query_cache_size": 128}),
                                knowledge_index=index, encoder=model)
    baseline_first, before = measure(baseline, cases)
    optimized_first, after_first = measure(optimized, cases)
    baseline_repeat, _ = measure(baseline, cases)
    optimized_repeat, after_repeat = measure(optimized, cases)
    signatures = lambda results: [[source.source_id for source in result.sources] for result in results]
    unchanged = signatures(before) == signatures(after_first) == signatures(after_repeat)
    assert unchanged, "Cache must not change retrieval results"
    eligible = [(case, result) for case, result in zip(cases, before) if case.gold.relevant_source_ids]
    hits = sum(bool(set(case.gold.relevant_source_ids) & {source.source_id for source in result.sources})
               for case, result in eligible)
    rows = [dict(ticket_id=case.input.ticket_id, expected_source_ids=case.gold.relevant_source_ids,
                 retrieved_source_ids=[source.source_id for source in result.sources], weak=result.weak,
                 reference_hit=bool(set(case.gold.relevant_source_ids) & {source.source_id for source in result.sources}))
            for case, result in zip(cases, before)]
    summary = dict(
        kind="retrieval_only_repeated_workload_not_end_to_end_accuracy", n_tickets=len(cases),
        model_loading_excluded=True, outputs_unchanged=unchanged,
        eligible_tickets=len(eligible), retrieval_hit_rate=hits / len(eligible) if eligible else 0,
        baseline_first=baseline_first, optimized_first=optimized_first,
        baseline_repeat=baseline_repeat, optimized_repeat=optimized_repeat,
        repeated_total_speedup=baseline_repeat["total_ms"] / optimized_repeat["total_ms"],
        baseline_encode_calls=baseline.cache_misses, optimized_encode_calls=optimized.cache_misses,
        optimized_cache_hits=optimized.cache_hits, tickets=rows,
    )
    output = Path(args.out)
    if output.resolve() == Path(args.gold).resolve():
        parser.error("Dataset and output must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"tickets", "baseline_first", "optimized_first", "baseline_repeat", "optimized_repeat"}}, indent=2))


if __name__ == "__main__":
    main()
