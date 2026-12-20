"""Explainable initial confidence heuristic; not a calibrated probability."""

import math
import re
from dataclasses import asdict, dataclass
from itertools import combinations

from .indexer import tokenize
from .retriever import STOPWORDS, RetrievedSource, prepare_query

ERROR_CODE = re.compile(r"\b[a-z]{2,}(?:-[a-z0-9]+)*-\d+[a-z0-9]*\b", re.IGNORECASE)
BASE_WEIGHTS = dict(retrieval_relevance=.40, error_code_match=.25,
                    ticket_clarity=.20, source_agreement=.15)


@dataclass(frozen=True)
class ConfidenceResult:
    score: float
    components: dict[str, float | None]
    weights: dict[str, float]
    reasons: list[str]

    def as_dict(self):
        return asdict(self)


def _agreement(sources, private_sources):
    if len(sources) < 2:
        return None
    descriptions = []
    roles = []
    for source in sources:
        record = private_sources.get(source.source_id, {})
        text = record.get("root_cause") or source.text
        descriptions.append(set(tokenize(text)) - STOPWORDS)
        roles.append(record.get("resolved_by_role"))
    scores = []
    for i, j in combinations(range(len(sources)), 2):
        # The same error with incompatible resolver roles often represents
        # alternative causes rather than independent corroboration.
        shared_error = set(sources[i].exact_identifiers) & set(sources[j].exact_identifiers)
        if shared_error and roles[i] and roles[j] and ((roles[i] == "developer") != (roles[j] == "developer")):
            scores.append(0.0)
        else:
            union = descriptions[i] | descriptions[j]
            scores.append(len(descriptions[i] & descriptions[j]) / len(union) if union else 0.0)
    return sum(scores) / len(scores)


def calculate_confidence(ticket, sources: list[RetrievedSource], *, is_clear: bool,
                         evidence_sufficient: bool = True, in_scope: bool = True,
                         private_sources: dict | None = None) -> ConfidenceResult:
    """Renormalize absent factors; duplicate passages never count as agreement."""
    sources = list({source.source_id: source for source in sources}.values())
    scores = [source.evidence_score for source in sources]
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Retrieval component scores must be finite values in [0, 1]")
    codes = {code.casefold() for code in ERROR_CODE.findall(prepare_query(ticket))}
    matched = {identifier.casefold() for source in sources for identifier in source.exact_identifiers}
    components = dict(
        retrieval_relevance=sum(scores) / len(scores) if scores else 0.0,
        error_code_match=len(codes & matched) / len(codes) if codes else None,
        ticket_clarity=1.0 if is_clear else 0.0,
        source_agreement=_agreement(sources, private_sources or {}),
    )
    total_weight = sum(BASE_WEIGHTS[name] for name, value in components.items() if value is not None)
    weights = {name: BASE_WEIGHTS[name] / total_weight if value is not None else 0.0
               for name, value in components.items()}
    score = sum(weights[name] * value for name, value in components.items() if value is not None)
    reasons = []
    if not codes:
        reasons.append("No error code supplied; error-match weight redistributed")
    if len(sources) < 2:
        reasons.append("Fewer than two distinct sources; agreement weight redistributed")
    if codes - matched:
        score = min(score, .55)
        reasons.append("Unmatched error codes limit confidence")
    if not is_clear:
        score = min(score, .4)
        reasons.append("Unclear ticket limits confidence")
    if not sources or not evidence_sufficient or not in_scope:
        score = 0.0
        reasons.append("No supported in-scope solution; confidence is zero")
    return ConfidenceResult(round(max(0.0, min(1.0, score)), 6), components, weights, reasons)
