"""Build and reload aligned dense/keyword indexes from knowledge-base data only."""

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings, load_settings
from .data_loader import load_module_notes, load_past_tickets
from .schemas import ModuleNote, PastTicket

TOKENIZER_VERSION = "erp-v1"
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Retain FIN-AP-217, VAL_LOCK and worker names as complete lexical tokens."""
    return TOKEN_PATTERN.findall(text.casefold())


@dataclass(frozen=True)
class SearchDocument:
    document_id: str
    source_id: str
    source_type: str
    text: str

    def as_dict(self) -> dict[str, str]:
        return dict(document_id=self.document_id, source_id=self.source_id,
                    source_type=self.source_type, text=self.text)


def prepare_documents(tickets: list[PastTicket], notes: list[ModuleNote]) -> tuple[list[SearchDocument], dict]:
    """Search symptoms separately from private diagnoses and repairs.

    Notes use short passages to keep later bullets within MiniLM's token limit.
    The second return value is private storage, never a search-result payload.
    """
    documents = []
    private_sources = {}
    for ticket in sorted(tickets, key=lambda t: t.ticket_id):
        if ticket.ticket_id in private_sources:
            raise ValueError("Duplicate historical source ID")
        text = "\n\n".join([
            f"Ticket ID: {ticket.ticket_id}", f"Subject: {ticket.subject}",
            f"Description:\n{ticket.description}",
            f"Attachments:\n{ticket.attachments_text or ''}",
            f"Error codes: {', '.join(ticket.error_codes)}",
            f"Configuration keys: {', '.join(ticket.config_keys)}",
        ])
        # Business diagnoses help retrieve initially vague historical inputs.
        # Developer diagnoses and every repair remain in the private store.
        if ticket.resolved_by_role != "developer":
            text += f"\n\nDocumented nondeveloper cause:\n{ticket.root_cause}"
        documents.append(SearchDocument(ticket.ticket_id, ticket.ticket_id, "ticket", text))
        private_sources[ticket.ticket_id] = ticket.model_dump(mode="json", exclude_unset=True)
    for note in sorted(notes, key=lambda n: n.id):
        if note.id in private_sources:
            raise ValueError("Duplicate module source ID")
        private_sources[note.id] = note.model_dump(mode="json")
        passages = []
        for line in note.text.splitlines():
            words = line.split()
            for start in range(0, len(words), 80):
                passages.append(" ".join(words[start:start + 80]))
        for number, passage in enumerate(passages):
            documents.append(SearchDocument(
                f"{note.id}:{number:04d}", note.id, "module_note",
                f"Module: {note.module}\nSource: {note.id}\n{passage}"))
    if not documents:
        raise ValueError("Cannot build an empty knowledge index")
    if len({doc.document_id for doc in documents}) != len(documents):
        raise ValueError("Duplicate document IDs")
    return documents, private_sources


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_embedding_model(settings: Settings):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        settings.local_embedding_model, device="cpu",
        cache_folder=str(settings.project_root / ".cache" / "huggingface"),
        trust_remote_code=False,
    )


def build_index(tickets_path: str | Path | None = None, *, settings: Settings | None = None,
                encoder=None) -> dict:
    """Rebuild from scratch in stable order, never append to an existing index."""
    import faiss
    import numpy as np
    from rank_bm25 import BM25Okapi

    settings = settings or load_settings()
    tickets = load_past_tickets(tickets_path if tickets_path is not None else settings.past_tickets_path)
    notes = load_module_notes(settings.module_notes_path)
    documents, private_sources = prepare_documents(tickets, notes)
    model = encoder if encoder is not None else create_embedding_model(settings)
    vectors = np.ascontiguousarray(model.encode(
        [doc.text for doc in documents], normalize_embeddings=True,
        convert_to_numpy=True, batch_size=settings.embedding_batch_size,
        show_progress_bar=False,
    ), dtype=np.float32)
    if (vectors.ndim != 2 or vectors.shape[0] != len(documents)
            or vectors.shape[1] == 0 or not np.isfinite(vectors).all()):
        raise ValueError("Embedding model returned invalid vectors")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Embedding model must return unit-normalized vectors")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    corpus = [tokenize(doc.text) for doc in documents]
    bm25 = BM25Okapi(corpus)
    if bm25.corpus_size != index.ntotal:
        raise ValueError("Dense and keyword index counts differ")
    destination = settings.index_dir
    destination.mkdir(parents=True, exist_ok=True)
    # Metadata is published last; its hashes detect interrupted replacement.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=destination) as staging:
        stage = Path(staging)
        faiss.write_index(index, str(stage / "tickets.faiss"))
        _write_json(stage / "bm25_corpus.json", corpus)
        _write_json(stage / "private_sources.json", private_sources)
        metadata = {
            "schema_version": "1.0", "embedding_model": settings.local_embedding_model,
            "document_preparation": "safe-business-causes-v2",
            "dimension": int(vectors.shape[1]), "normalized": True,
            "tokenizer_version": TOKENIZER_VERSION,
            "document_count": len(documents), "ticket_count": len(tickets),
            "module_note_count": len(notes),
            "documents": [doc.as_dict() for doc in documents],
            "files": {name: _digest(stage / name) for name in
                      ("tickets.faiss", "bm25_corpus.json", "private_sources.json")},
        }
        _write_json(stage / "metadata.json", metadata)
        for name in ("tickets.faiss", "bm25_corpus.json", "private_sources.json", "metadata.json"):
            os.replace(stage / name, destination / name)
    return metadata


@dataclass
class KnowledgeIndex:
    """Search artifacts only; private resolution records are deliberately absent."""
    vector_index: Any
    bm25: Any
    metadata: dict
    corpus: list[list[str]]


def load_index(path: str | Path | None = None) -> KnowledgeIndex:
    """Reload FAISS and reconstruct BM25 from JSON without pickle files."""
    import faiss
    from rank_bm25 import BM25Okapi

    directory = Path(path) if path is not None else load_settings().index_dir
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != "1.0" or metadata.get("tokenizer_version") != TOKENIZER_VERSION:
        raise ValueError("Unsupported index version; rebuild the index")
    for name in ("tickets.faiss", "bm25_corpus.json", "private_sources.json"):
        if _digest(directory / name) != metadata["files"][name]:
            raise ValueError(f"Inconsistent index file {name}; rebuild the index")
    corpus = json.loads((directory / "bm25_corpus.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(directory / "tickets.faiss"))
    count = metadata["document_count"]
    if not count or not (index.ntotal == len(corpus) == len(metadata["documents"]) == count):
        raise ValueError("Index document counts do not match; rebuild the index")
    if index.d != metadata["dimension"]:
        raise ValueError("Index dimensions do not match; rebuild the index")
    return KnowledgeIndex(index, BM25Okapi(corpus), metadata, corpus)
