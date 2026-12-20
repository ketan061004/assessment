"""Explicit viewer allowlists. CLI identity options are trusted caller context."""

import json
import re
from pathlib import Path

from pydantic import ValidationError

from .schemas import Prediction

ROLES = frozenset({"client", "support", "functional", "developer"})
TICKET_ID = re.compile(r"T-[0-9]{4,6}\Z")
REPAIR_MARKERS = re.compile(
    r"\b(?:select\s+.+?\s+from|delete\s+from|update\s+\w+\s+set|alter\s+table|drop\s+table)\b"
    r"|\bHF-\d[\w.-]*|\b[\w-]+-worker\b|\b[a-z][a-z0-9]*_[a-z0-9_]+\b"
    r"|\b(?:clear|repair|restart|stop|rebuild)\b.{0,60}\b(?:database|trust store|renderer|spooler|cache|blocking task)\b",
    re.IGNORECASE | re.DOTALL,
)


class SecurityError(ValueError):
    """Safe error message with no prediction contents or repair details."""


def can_access_technical_solution(role, user=None, assigned_to=None) -> bool:
    return (role == "developer" and isinstance(user, str) and bool(user.strip())
            and isinstance(assigned_to, str) and bool(assigned_to.strip())
            and user == assigned_to)


def technical_public_solution():
    return dict(summary="The ticket has been escalated to the technical team.",
                steps=["Wait for the technical team's confirmation before retrying."], audience="client")


def public_content_is_safe(content: dict, private_sources: dict | None = None) -> bool:
    """Conservative repair-marker guard, supplemented by known private phrases.

    This is defense in depth, not a general semantic secret detector. Technical
    viewers are protected primarily by fixed text and explicit allowlists.
    """
    # Inspect values rather than structural field names such as suggested_rewrite.
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for child in value.values():
                yield from strings(child)
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)
    text = " ".join(strings(content))
    if REPAIR_MARKERS.search(text):
        return False
    normalized = " ".join(text.casefold().split())
    for source in (private_sources or {}).values():
        if source.get("resolved_by_role") != "developer":
            continue
        for phrase in [source.get("root_cause", ""), *source.get("resolution_steps", [])]:
            phrase = " ".join(phrase.casefold().split())
            if len(phrase) >= 15 and phrase in normalized:
                return False
    return True


def render_view(prediction: Prediction | dict, *, role: str, user=None, assigned_to=None) -> dict:
    """Construct new fields rather than serializing and deleting hidden fields.

    Neither prediction extras nor ticket text can supply role/user/assignment.
    On technical tickets ALL free-form public text is replaced, even if a stored
    prediction has accidentally copied a repair into a public field.
    """
    if not isinstance(role, str) or role not in ROLES:
        raise SecurityError("Invalid viewer role")
    try:
        # Revalidate even model instances, which may have been mutated after creation.
        raw = prediction.model_dump() if isinstance(prediction, Prediction) else prediction
        record = Prediction.model_validate(raw)
    except (ValidationError, TypeError, ValueError):
        raise SecurityError("Prediction is invalid; access denied") from None
    if not TICKET_ID.fullmatch(record.ticket_id):
        raise SecurityError("Prediction identifier is invalid; access denied")
    technical = record.requires_technical_team or record.technical_solution is not None
    result = {"ticket_id": record.ticket_id, "classification": {"module": record.classification.module},
              "visibility": record.visibility}
    if technical:
        result["solution"] = technical_public_solution()
        result["summary"] = ("The ticket has been escalated to the technical team." if role == "client"
                             else "Technical investigation is required; developer repair details are restricted.")
        if can_access_technical_solution(role, user, assigned_to) and record.technical_solution is not None:
            repair = record.technical_solution
            result["technical_solution"] = {
                "root_cause_hypothesis": repair.root_cause_hypothesis,
                "fix_steps": list(repair.fix_steps),
                "affected_components": list(repair.affected_components),
            }
    elif record.visibility == "manual":
        result["solution"] = None
        result["summary"] = "This ticket requires manual review."
    else:
        safe = record.solution
        if not public_content_is_safe({"summary": safe.summary, "steps": safe.steps}):
            raise SecurityError("Public content requires manual review; access denied")
        result["solution"] = {"summary": safe.summary, "steps": list(safe.steps), "audience": safe.audience}
        result["summary"] = safe.summary
    return result


def load_prediction_for_view(path: str | Path, ticket_id: str) -> Prediction:
    """Reject malformed/ambiguous files without echoing JSON or validation input."""
    if not isinstance(ticket_id, str) or not TICKET_ID.fullmatch(ticket_id):
        raise SecurityError("Invalid ticket identifier")
    found = None
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise SecurityError("Duplicate JSON fields; access denied")
            result[key] = value
        return result
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                value = json.loads(line, object_pairs_hook=unique_object)
                if not isinstance(value, dict):
                    raise SecurityError("Prediction file is invalid; access denied")
                if value.get("ticket_id") == ticket_id:
                    if found is not None:
                        raise SecurityError("Duplicate ticket records; access denied")
                    found = Prediction.model_validate(value)
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, SecurityError):
            raise
        raise SecurityError("Prediction file cannot be read or validated; access denied") from None
    if found is None:
        raise SecurityError("Ticket not found")
    return found
