"""Independent retrieval smoke check using the real saved index and encoder.

Run from the repository root: python -m scripts.check_retrieval
No practice labels or OpenAI calls are used.
"""

import json

from solution.retriever import HybridRetriever


def main():
    retriever = HybridRetriever()
    cases = [
        ("Unable to post bill FIN-AP-217", "T-10001", False),
        ("Serial upload drops leading zeros INV-SER-014", "T-10038", False),
        ("Cash book include cancelled payments for review", "MOD-FINANCE", False),
        ("not working please help", None, True),
        ("report is wrong", None, True),
        ("Write a recipe for banana pancakes", None, True),
        ("ZZZ-999-123", None, True),
    ]
    for query, expected_source, expected_weak in cases:
        result = retriever.retrieve(query)
        ids = [source.source_id for source in result.sources]
        print(json.dumps(dict(query=query, source_ids=ids, weak=result.weak,
                              reasons=result.reasons), ensure_ascii=False))
        assert result.weak == expected_weak, f"Unexpected weak flag for {query}"
        assert len(ids) == len(set(ids)), "Duplicate source IDs"
        if expected_source is not None:
            assert expected_source in ids, f"Missing expected source {expected_source}"
    print("PASS: real semantic/keyword retrieval, identifiers, source deduplication and weak-query checks.")


if __name__ == "__main__":
    main()
