"""Bounded OpenAI Responses calls with structured JSON and sanitized failures."""

from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                    AuthenticationError, OpenAI, OpenAIError, RateLimitError)

from .classifier import SYSTEM_INSTRUCTIONS, TicketAnalysis
from .config import Settings, load_settings


from .telemetry import LLMResponse, estimate_cost, token_rates


class LLMFailure(Exception):
    def __init__(self, category: str, receipt: LLMResponse | None = None):
        super().__init__(category)
        self.category = category
        self.receipt = receipt


class OpenAILLM:
    def __init__(self, settings: Settings | None = None, *, client=None):
        self.settings = settings or load_settings()
        self.client = client

    def complete(self, payload: str) -> LLMResponse:
        settings = self.settings
        try:
            settings.require_llm()
            token_rates(settings)
        except ValueError:
            raise LLMFailure("configuration_error") from None
        if len(payload) > settings.llm_max_context_chars:
            raise LLMFailure("context_limit")
        if self.client is None:
            self.client = OpenAI(api_key=settings.openai_api_key.get_secret_value(),
                                 timeout=settings.llm_timeout_seconds,
                                 max_retries=settings.llm_max_retries)
        options = {}
        if settings.openai_model.startswith(("gpt-5", "gpt-6")):
            options["reasoning"] = {"effort": "low"}
        try:
            response = self.client.responses.create(
                model=settings.openai_model, store=False, service_tier="default",
                input=[{"role": "system", "content": SYSTEM_INSTRUCTIONS},
                       {"role": "user", "content": payload}],
                text={"format": {"type": "json_schema", "name": "ticket_analysis",
                                 "strict": True, "schema": TicketAnalysis.model_json_schema()}},
                max_output_tokens=settings.llm_max_output_tokens, **options,
            )
        except RateLimitError:
            raise LLMFailure("rate_limit") from None
        except APITimeoutError:
            raise LLMFailure("timeout") from None
        except AuthenticationError:
            raise LLMFailure("authentication_error") from None
        except APIConnectionError:
            raise LLMFailure("connection_error") from None
        except APIStatusError:
            raise LLMFailure("api_status_error") from None
        except OpenAIError:
            raise LLMFailure("api_error") from None
        usage = response.usage
        details = getattr(usage, "input_tokens_details", None)
        write_details = getattr(details, "cache_write_tokens_details", None)
        write_total = getattr(details, "cache_write_tokens", 0) or 0
        write_12h = getattr(write_details, "ttl_12h_tokens", 0) or 0
        receipt = LLMResponse(
            response.output_text or "", getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
            getattr(details, "cached_tokens", 0) or 0,
            max(0, write_total - write_12h), write_12h, usage is not None,
        )
        if response.status != "completed":
            raise LLMFailure("incomplete_response", receipt)
        if not receipt.text:
            raise LLMFailure("refusal_or_empty_response", receipt)
        return receipt
