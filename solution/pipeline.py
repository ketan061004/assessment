"""Reusable retrieval and one-call LLM ticket processing."""

from time import perf_counter
import re

from .config import load_settings
from .generator import SolutionGenerator, fallback_prediction
from .retriever import HybridRetriever
from .schemas import TicketInput
from .telemetry import elapsed_ms
from .retriever import prepare_query

PROVIDER_BLOCKS = {"rate_limit", "authentication_error", "configuration_error", "connection_error"}


class TicketAssistant:
    def __init__(self, settings=None, *, retriever=None, generator=None):
        self.settings = settings or load_settings()
        self.retriever = retriever
        self.generator = generator if generator is not None else SolutionGenerator(self.settings)
        self.provider_blocked_reason = None

    def process(self, ticket: TicketInput | dict):
        started = perf_counter()
        original = ticket.model_dump(exclude_unset=True) if isinstance(ticket, TicketInput) else ticket
        identifier = original.get("ticket_id") if isinstance(original, dict) else None
        ticket_id = identifier if isinstance(identifier, str) else "invalid-ticket"
        try:
            ticket = TicketInput.model_validate(original)
        except (ValueError, TypeError):
            return fallback_prediction(ticket_id, settings=self.settings, reason="invalid_input", started=started)
        if self.provider_blocked_reason:
            prediction = fallback_prediction(ticket.ticket_id, settings=self.settings,
                                             reason="provider_circuit_open", started=started)
            prediction.debug["provider_block"] = self.provider_blocked_reason
            return prediction
        error_codes = re.findall(r"\b[A-Za-z]{2,}(?:-[A-Za-z0-9]+)*-\d+[A-Za-z0-9]*\b", prepare_query(ticket))
        try:
            if self.retriever is None:
                self.retriever = HybridRetriever(settings=self.settings)
            retrieval = self.retriever.retrieve(ticket)
        except Exception:
            prediction = fallback_prediction(ticket.ticket_id, settings=self.settings,
                                             reason="retrieval_unavailable", started=started)
        else:
            try:
                prediction = self.generator.generate(ticket, retrieval, started=started)
                # Check even injected/custom generator implementations at the boundary.
                from .schemas import Prediction
                prediction = Prediction.model_validate(prediction.model_dump())
                from .security import render_view
                render_view(prediction, role="client")  # fail closed before returning an internal record
            except Exception:
                # Never expose provider/input text, and never drop a failed ticket.
                prediction = fallback_prediction(ticket.ticket_id, settings=self.settings,
                                                 reason="processing_failure", started=started)
        prediction.debug["error_code_count"] = len(set(code.casefold() for code in error_codes))
        reason = prediction.debug.get("reason")
        if prediction.debug.get("fallback") and reason in PROVIDER_BLOCKS:
            self.provider_blocked_reason = reason
        # Stamp after final validation/security checks, including cold loading.
        prediction.telemetry.latency_ms = elapsed_ms(started)
        return prediction
