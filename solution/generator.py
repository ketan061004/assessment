"""Generate validated predictions; private repairs never enter model context."""

import hashlib
import json
from time import perf_counter

from .classifier import validate_analysis
from .config import Settings, load_settings
from .llm import LLMFailure, LLMResponse, OpenAILLM
from .confidence import calculate_confidence
from .telemetry import build_telemetry as _telemetry
from .telemetry import cost_status
from .retriever import RetrievalResult
from .schemas import PastTicket, Prediction, TicketInput
from .security import public_content_is_safe, technical_public_solution


def load_private_sources(settings: Settings) -> dict:
    metadata = json.loads((settings.index_dir / "metadata.json").read_text(encoding="utf-8"))
    raw = (settings.index_dir / "private_sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["files"]["private_sources.json"]:
        raise ValueError("Private source store does not match index")
    return json.loads(raw)


def fallback_prediction(ticket_id: str, *, settings: Settings, reason: str,
                        started: float | None = None, receipt: LLMResponse | None = None) -> Prediction:
    started = perf_counter() if started is None else started
    return Prediction.model_validate(dict(
        ticket_id=ticket_id,
        solvable_by_ai=dict(value=True, confidence=0.0,
                           reason="Automated assessment was unavailable; scope requires manual review."),
        clarity=dict(is_clear=False, missing_information=["Manual assessment of the original ticket"],
                     suggested_rewrite="Please provide [affected action], [document reference], [exact error] and [expected result]."),
        classification=dict(module="other"), requires_technical_team=False,
        visibility="manual", solution=None, technical_solution=None, citations=[],
        similar_ticket_ids=[], confidence=0.0, telemetry=_telemetry(settings, started, receipt),
        debug=dict(fallback=True, reason=reason,
                   usage_status="reported" if receipt and receipt.usage_available else "unavailable",
                   cost_status=cost_status(receipt, settings, no_call=reason in {
                       "invalid_input", "retrieval_unavailable", "configuration_error", "context_limit", "provider_circuit_open"})),
    ))


class SolutionGenerator:
    def __init__(self, settings: Settings | None = None, *, llm=None, private_sources=None):
        self.settings = settings or load_settings()
        self.llm = llm if llm is not None else OpenAILLM(self.settings)
        self.private_sources = private_sources

    def _evidence(self, retrieval: RetrievalResult):
        if self.private_sources is None:
            self.private_sources = load_private_sources(self.settings)
        evidence, allowed, technical = [], {}, {}
        for hit in retrieval.sources if not retrieval.weak else []:
            original = self.private_sources.get(hit.source_id)
            if original is None:
                raise ValueError("Unknown retrieval source")
            item = dict(id=hit.source_id, source_type=hit.source_type,
                        symptoms=hit.text, passages=hit.passages, developer_only=False)
            if hit.source_type == "ticket":
                past = PastTicket.model_validate(original)
                if past.ticket_id != hit.source_id:
                    raise ValueError("Source ID mismatch")
                if past.resolved_by_role == "developer":
                    item["developer_only"] = True
                    technical[hit.source_id] = past
                else:
                    item.update(root_cause=past.root_cause, solution=past.solution,
                                resolution_steps=past.resolution_steps)
            elif hit.source_type != "module_note" or original.get("id") != hit.source_id:
                raise ValueError("Source type mismatch")
            evidence.append(item)
            allowed[hit.source_id] = hit
        return evidence, allowed, technical

    def generate(self, ticket: TicketInput, retrieval: RetrievalResult, *, started=None) -> Prediction:
        started = perf_counter() if started is None else started
        receipt = None
        try:
            evidence, allowed, technical = self._evidence(retrieval)
            payload = json.dumps(dict(ticket=ticket.model_dump(mode="json", exclude_unset=True),
                                      allowed_source_ids=list(allowed), evidence=evidence,
                                      retrieval_weak=retrieval.weak), ensure_ascii=False)
            receipt = self.llm.complete(payload)
            analysis = validate_analysis(receipt.text)
            if analysis.ticket_id != ticket.ticket_id:
                raise ValueError("Response ticket ID mismatch")
            ids = list(dict.fromkeys(analysis.citation_ids))
            if any(source_id not in allowed for source_id in ids):
                raise ValueError("Citation not present in supplied evidence")
            in_scope = analysis.solvable_by_ai.value
            sufficient = analysis.evidence_sufficient and not retrieval.weak and bool(ids)
            developer_sources = [technical[source_id] for source_id in ids if source_id in technical]
            needs_developer = in_scope and (analysis.requires_technical_team or bool(developer_sources))
            clarity = analysis.clarity.model_dump()
            reason = analysis.solvable_by_ai.reason
            solution = analysis.solution.model_dump() if analysis.solution is not None else None
            technical_solution = None
            if not in_scope:
                visibility, solution, ids = "manual", None, []
            elif needs_developer:
                visibility = "technical_restricted"
                # Replace all free-form public explanations on technical tickets.
                reason = "This support issue requires technical investigation."
                solution = technical_public_solution()
                if not clarity["is_clear"]:
                    clarity = dict(is_clear=False,
                                   missing_information=["Affected document and exact error", "Current processing and approval status"],
                                   suggested_rewrite="For [document] during [action], [exact error] occurred. Current processing and approval status: [status].")
                else:
                    clarity = dict(is_clear=True, missing_information=[], suggested_rewrite=None)
                if sufficient and developer_sources:
                    technical_solution = dict(
                        root_cause_hypothesis="; ".join(past.root_cause for past in developer_sources),
                        # Keep the original solution's prerequisites and limits,
                        # which may be omitted by its shorter step list.
                        fix_steps=list(dict.fromkeys(step for past in developer_sources
                                                     for step in [past.solution, *past.resolution_steps])),
                        affected_components=[],
                    )
            else:
                visibility = "direct"
                if not sufficient:
                    ids = []
                    solution = dict(summary="No reliable documented solution is available for this ticket.",
                                    steps=["Provide the affected document, exact error and relevant status for functional investigation."],
                                    audience="support")
                elif solution is None:
                    raise ValueError("Missing public solution")
            confidence_result = calculate_confidence(
                ticket, [allowed[source_id] for source_id in ids], is_clear=clarity["is_clear"],
                evidence_sufficient=sufficient, in_scope=in_scope, private_sources=self.private_sources,
            )
            confidence = confidence_result.score
            prediction = dict(
                ticket_id=ticket.ticket_id,
                solvable_by_ai=dict(value=in_scope, confidence=min(confidence, 0.9), reason=reason),
                clarity=clarity, classification=analysis.classification.model_dump(),
                requires_technical_team=needs_developer, visibility=visibility,
                solution=solution, technical_solution=technical_solution,
                citations=[dict(id=source_id, source_type=allowed[source_id].source_type,
                                relevance=allowed[source_id].evidence_score, quote=None) for source_id in ids],
                similar_ticket_ids=[source_id for source_id in ids if allowed[source_id].source_type == "ticket"],
                confidence=confidence, telemetry=_telemetry(self.settings, started, receipt),
                debug=dict(fallback=False, evidence_sufficient=sufficient,
                           confidence=confidence_result.as_dict(),
                           usage_status="reported" if receipt.usage_available else "unavailable",
                           cost_status=cost_status(receipt, self.settings)),
            )
            if not public_content_is_safe({"reason": reason, "clarity": clarity, "solution": solution}, self.private_sources):
                return fallback_prediction(ticket.ticket_id, settings=self.settings, reason="unsafe_public_content",
                                           started=started, receipt=receipt)
            return Prediction.model_validate(prediction)
        except LLMFailure as exc:
            return fallback_prediction(ticket.ticket_id, settings=self.settings, reason=exc.category,
                                       started=started, receipt=exc.receipt)
        except (ValueError, TypeError, KeyError, OSError):
            return fallback_prediction(ticket.ticket_id, settings=self.settings, reason="invalid_output_or_evidence",
                                       started=started, receipt=receipt)
