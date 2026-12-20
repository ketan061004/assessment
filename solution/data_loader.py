"""Validated loaders. Evaluation cases are never loaded by knowledge-base APIs."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .config import load_settings
from .schemas import EvaluationCase, ModuleNote, PastTicket, TicketInput

T = TypeVar("T", bound=BaseModel)
MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")


class DataLoadError(ValueError):
    """Data is malformed; messages identify the file and record without its contents."""


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise DataLoadError(f"Cannot read {path} ({type(exc).__name__})") from None


def _validate(model: type[T], value, location: str) -> T:
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])) or "record" for e in exc.errors())
        raise DataLoadError(f"Invalid {model.__name__} at {location}; fields: {fields}") from None


def _unique(records: list[T], get_id, path: Path) -> list[T]:
    seen = set()
    for number, record in enumerate(records, 1):
        identifier = get_id(record)
        if identifier in seen:
            raise DataLoadError(f"Duplicate ticket ID at {path}, record {number}")
        seen.add(identifier)
    return records


def _load_array(path: Path, model: type[T]) -> list[T]:
    try:
        values = json.loads(_read(path))
    except json.JSONDecodeError as exc:
        raise DataLoadError(f"Invalid JSON at {path}, line {exc.lineno}") from None
    if not isinstance(values, list):
        raise DataLoadError(f"Expected a JSON array at {path}")
    return [_validate(model, item, f"{path}, record {i}") for i, item in enumerate(values, 1)]


def load_past_tickets(path: str | Path | None = None) -> list[PastTicket]:
    source = Path(path) if path is not None else load_settings().past_tickets_path
    return _unique(_load_array(source, PastTicket), lambda t: t.ticket_id, source)


def load_module_notes(path: str | Path | None = None) -> list[ModuleNote]:
    directory = Path(path) if path is not None else load_settings().module_notes_path
    notes = []
    for module in MODULES:
        source = directory / f"{module}.txt"
        text = _read(source)
        if not text.strip():
            raise DataLoadError(f"Empty module note at {source}")
        notes.append(ModuleNote(id=f"MOD-{module.upper()}", module=module, text=text))
    return notes


def load_input_tickets(path: str | Path) -> list[TicketInput]:
    """Read JSONL; blank lines are ignored, invalid records fail with line numbers."""
    source = Path(path)
    tickets = []
    for number, line in enumerate(_read(source).splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            raise DataLoadError(f"Invalid JSON at {source}, line {number}") from None
        tickets.append(_validate(TicketInput, value, f"{source}, line {number}"))
    return _unique(tickets, lambda t: t.ticket_id, source)


def load_evaluation_data(path: str | Path | None = None) -> list[EvaluationCase]:
    source = Path(path) if path is not None else load_settings().evaluation_path
    return _unique(_load_array(source, EvaluationCase), lambda t: t.input.ticket_id, source)
