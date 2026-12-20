"""Local hybrid retrieval with source-level rank fusion and explicit abstention."""

from dataclasses import asdict, dataclass, field
from collections import OrderedDict
from typing import Mapping

import numpy as np

from .config import Settings, load_settings
from .indexer import KnowledgeIndex, create_embedding_model, load_index, tokenize
from .schemas import TicketInput

# Remove conversational filler from evidence checks, not meaningful ERP terms.
STOPWORDS = frozenset("a an the and or but of to in on at for from with by is are was were be been it its this that these those i we you our my their they as can could would should do does did have has had not no please pls help issue problem system working work check urgent again since today yesterday something anything need unable".split())
GENERIC_TERMS = frozenset("report wrong page screen error broken stuck failed failure thing things sort fix going cannot cant".split())


def prepare_query(ticket: TicketInput | Mapping[str, object] | str) -> str:
    if isinstance(ticket, str):
        return ticket.strip()
    values = ticket.model_dump() if isinstance(ticket, TicketInput) else ticket
    parts = [values.get(name) for name in ("subject", "description", "attachments_text")]
    if any(value is not None and not isinstance(value, str) for value in parts):
        raise ValueError("Query fields must be strings or null")
    return " ".join(value.strip() for value in parts if value and value.strip())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Use one-based ranks; count each source at most once per ranking."""
    if k < 1:
        raise ValueError("RRF k must be positive")
    scores = {}
    for ranking in rankings:
        unique = list(dict.fromkeys(ranking))
        for rank, source_id in enumerate(unique, 1):
            scores[source_id] = scores.get(source_id, 0.0) + 1.0 / (k + rank)
    return scores


def _identifiers(tokens: set[str]) -> set[str]:
    return {token for token in tokens if "_" in token or
            ("-" in token and any(c.isdigit() for c in token)
             and not token.startswith("t-"))}


@dataclass(frozen=True)
class RetrievedSource:
    source_id: str
    source_type: str
    document_id: str
    text: str
    rrf_score: float
    semantic_score: float
    keyword_score: float
    lexical_coverage: float
    evidence_score: float
    exact_identifiers: list[str]
    module_match: bool
    relevant: bool
    passages: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievalResult:
    sources: list[RetrievedSource]
    weak: bool
    reasons: list[str]
    candidates: list[RetrievedSource] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


class HybridRetriever:
    """Reuse one encoder/index per process; never return private resolution data.

    Scores measure retrieval evidence, not probability of a correct solution.
    Retrieval does not decide whether a request is a support problem.
    """
    def __init__(self, *, settings: Settings | None = None,
                 knowledge_index: KnowledgeIndex | None = None, encoder=None):
        self.settings = settings or load_settings()
        self.index = knowledge_index if knowledge_index is not None else load_index(self.settings.index_dir)
        if self.index.metadata["embedding_model"] != self.settings.local_embedding_model:
            raise ValueError("Embedding model differs from index; rebuild or use the indexed model")
        self.encoder = encoder
        self.documents = self.index.metadata["documents"]
        self.document_tokens = [set(tokenize(doc["text"])) for doc in self.documents]
        self.source_rows = {}
        for row, document in enumerate(self.documents):
            self.source_rows.setdefault(document["source_id"], []).append(row)
        self._query_vectors = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    def retrieve(self, ticket: TicketInput | Mapping[str, object] | str,
                 *, top_k: int | None = None) -> RetrievalResult:
        limit = self.settings.retrieval_top_k if top_k is None else top_k
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 20:
            raise ValueError("top_k must be an integer from 1 to 20")
        query = prepare_query(ticket)
        tokens = set(tokenize(query)) - STOPWORDS
        if not tokens or tokens <= GENERIC_TERMS:
            return RetrievalResult([], True, ["Query contains no specific searchable information"])
        identifiers = _identifiers(tokens)
        vector = self._query_vectors.get(query)
        if vector is not None:
            self.cache_hits += 1
            self._query_vectors.move_to_end(query)
        else:
            self.cache_misses += 1
            if self.encoder is None:
                self.encoder = create_embedding_model(self.settings)
            vector = np.ascontiguousarray(self.encoder.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False,
            ), dtype=np.float32)
        dimension = self.index.metadata["dimension"]
        if (vector.shape != (1, dimension) or not np.isfinite(vector).all()
                or not np.allclose(np.linalg.norm(vector, axis=1), 1, atol=1e-4)):
            raise ValueError("Query embedding is invalid or incompatible with the index")
        if self.settings.retrieval_query_cache_size and query not in self._query_vectors:
            self._query_vectors[query] = vector.copy()
            while len(self._query_vectors) > self.settings.retrieval_query_cache_size:
                self._query_vectors.popitem(last=False)
        count = len(self.documents)
        # Search all passages for source deduplication; corpus is small and flat.
        dense_scores, dense_rows = self.index.vector_index.search(vector, count)
        semantic = {int(row): float(score) for row, score in zip(dense_rows[0], dense_scores[0]) if row >= 0}
        keyword = np.asarray(self.index.bm25.get_scores(sorted(tokens)), dtype=float)
        if keyword.shape != (count,) or not np.isfinite(keyword).all():
            raise ValueError("Keyword index returned invalid scores")
        exact = {row: sorted(identifiers & words) for row, words in enumerate(self.document_tokens)}

        def source_ranking(rows):
            ids = dict.fromkeys(self.documents[row]["source_id"] for row in rows)
            return list(ids)[:max(limit, self.settings.retrieval_candidate_k)]

        dense_order = sorted(semantic, key=lambda row: (-semantic[row], self.documents[row]["document_id"]))
        keyword_order = sorted((row for row in range(count) if keyword[row] > 0),
                               key=lambda row: (-keyword[row], self.documents[row]["document_id"]))
        exact_order = sorted((row for row in range(count) if exact[row]),
                             key=lambda row: (-len(exact[row]), -semantic.get(row, -1),
                                              self.documents[row]["document_id"]))
        rankings = [source_ranking(dense_order), source_ranking(keyword_order)]
        if exact_order:
            rankings.append(source_ranking(exact_order))
        fused = reciprocal_rank_fusion(rankings, self.settings.retrieval_rrf_k)
        if isinstance(ticket, TicketInput):
            module_hint = ticket.module
        elif isinstance(ticket, Mapping):
            module_hint = ticket.get("module")
        else:
            module_hint = None
        candidates = []
        for source_id, rrf in fused.items():
            rows = self.source_rows[source_id]
            # Choose supporting passages using both channels; never combine
            # one passage's semantic score with another's lexical coverage.
            support = []
            for row in rows:
                shared_count = len(tokens & (self.document_tokens[row] - STOPWORDS))
                coverage = shared_count / len(tokens)
                cosine = semantic.get(row, -1.0)
                evidence = 0.7 * max(0.0, cosine) + 0.3 * coverage
                if exact[row]:
                    evidence = max(evidence, 0.95)
                relevant = (bool(exact[row]) or (len(tokens) >= 2
                            and cosine >= self.settings.retrieval_semantic_threshold
                            and coverage >= min(self.settings.retrieval_lexical_threshold, 2 / len(tokens))))
                relevant = relevant and evidence >= self.settings.retrieval_min_score
                support.append((relevant, bool(exact[row]), evidence, cosine, coverage, row))
            support.sort(reverse=True)
            relevant, _, evidence, cosine, coverage, row = support[0]
            doc = self.documents[row]
            module_match = bool(module_hint and source_id == f"MOD-{str(module_hint).upper()}")
            # A portal module is an unreliable hint; it cannot make a weak hit relevant.
            boosted_rrf = rrf * (1.05 if module_match and relevant else 1.0)
            passages = [{"document_id": self.documents[item[-1]]["document_id"],
                         "text": self.documents[item[-1]]["text"]}
                        for item in support[:3] if item[0]]
            candidates.append(RetrievedSource(
                source_id, doc["source_type"], doc["document_id"], doc["text"],
                boosted_rrf, cosine, float(keyword[row]), coverage, evidence,
                exact[row], module_match, relevant, passages,
            ))
        candidates.sort(key=lambda hit: (-hit.rrf_score, -hit.evidence_score, hit.source_id))
        sources = [hit for hit in candidates if hit.relevant][:limit]
        reasons = [] if sources else ["No source met the semantic and lexical evidence thresholds"]
        unmatched = identifiers - set().union(*(set(hit.exact_identifiers) for hit in candidates))
        if unmatched:
            reasons.append("Some query identifiers have no exact knowledge-base match")
        return RetrievalResult(sources, not bool(sources), reasons, candidates[:limit])


def retrieve_sources(ticket: TicketInput | Mapping[str, object] | str, *,
                     retriever: HybridRetriever | None = None, top_k: int | None = None) -> RetrievalResult:
    """Convenience API; pass a shared retriever for repeated ticket processing."""
    return (retriever if retriever is not None else HybridRetriever()).retrieve(ticket, top_k=top_k)
