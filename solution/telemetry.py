"""Monotonic timing, reported token accounting and honest latency summaries."""

import math
from dataclasses import dataclass
from time import perf_counter

from .config import Settings


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_30m_tokens: int = 0
    cache_write_12h_tokens: int = 0
    usage_available: bool = True

    def __post_init__(self):
        counts = (self.input_tokens, self.output_tokens, self.cached_tokens,
                  self.cache_write_30m_tokens, self.cache_write_12h_tokens)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Token counts must be nonnegative integers")
        if sum(counts[2:]) > self.input_tokens:
            raise ValueError("Cached and cache-write tokens exceed total input")


def token_rates(settings: Settings) -> tuple[float, float, float]:
    explicit = (settings.llm_input_usd_per_million, settings.llm_output_usd_per_million,
                settings.llm_cached_usd_per_million)
    if all(rate is not None for rate in explicit):
        return explicit
    # Standard short-context text rates, verified from official model docs
    # on 2026-12-20: https://developers.openai.com/api/docs/models/gpt-6.3-astra
    if settings.openai_model == "gpt-6.3-astra" and all(rate is None for rate in explicit):
        return 8.0, 40.0, 0.4
    raise ValueError("Configure all three LLM token rates for this model")


def estimate_cost(receipt: LLMResponse, settings: Settings) -> float:
    """Cost from actual reported usage at configured rates; not a billing receipt."""
    input_rate, output_rate, cached_rate = token_rates(settings)
    writes = receipt.cache_write_30m_tokens + receipt.cache_write_12h_tokens
    regular = receipt.input_tokens - receipt.cached_tokens - writes
    if writes and settings.openai_model != "gpt-6.3-astra":
        raise ValueError("Cache-write pricing for this model is not configured")
    return (regular * input_rate + receipt.cached_tokens * cached_rate
            + receipt.cache_write_30m_tokens * input_rate * 1.25
            + receipt.cache_write_12h_tokens * input_rate * 2.5
            + receipt.output_tokens * output_rate) / 1_000_000


def elapsed_ms(started: float) -> float:
    return max(0.0, (perf_counter() - started) * 1000)


def build_telemetry(settings: Settings, started: float, receipt: LLMResponse | None = None) -> dict:
    try:
        cost = estimate_cost(receipt, settings) if receipt and receipt.usage_available else 0.0
    except ValueError:
        cost = 0.0  # debug cost_status must indicate unknown pricing, never free usage
    return dict(latency_ms=elapsed_ms(started),
                input_tokens=receipt.input_tokens if receipt else 0,
                output_tokens=receipt.output_tokens if receipt else 0,
                cost_usd=cost,
                model=settings.openai_model or "unconfigured")


def cost_status(receipt: LLMResponse | None, settings: Settings, *, no_call: bool = False) -> str:
    if receipt and receipt.usage_available:
        try:
            estimate_cost(receipt, settings)
        except ValueError:
            return "unknown_pricing"
        return "estimated_from_reported_usage"
    return "no_call" if no_call else "unknown"


def summarize_performance(predictions, *, expected_count: int | None = None,
                          threshold_ms: float = 15000.0, required_fraction: float = .95) -> dict:
    records = list(predictions)
    if not math.isfinite(threshold_ms) or threshold_ms <= 0 or not 0 < required_fraction <= 1:
        raise ValueError("Invalid performance target")
    expected = len(records) if expected_count is None else expected_count
    if type(expected) is not int or expected < 0 or len(records) > expected:
        raise ValueError("Invalid expected ticket count")
    latencies = sorted(record.telemetry.latency_ms for record in records)
    if any(not math.isfinite(value) or value < 0 for value in latencies):
        raise ValueError("Latencies must be finite and nonnegative")
    within = sum(value <= threshold_ms for value in latencies)
    fallbacks = sum(bool(record.debug.get("fallback", False)) for record in records)
    complete = bool(expected) and len(records) == expected
    target_met = complete and within >= math.ceil(required_fraction * expected)
    known_cost = [record.telemetry.cost_usd for record in records
                  if record.debug.get("cost_status") in {"estimated_from_reported_usage", "no_call"}]
    return dict(
        expected_tickets=expected, processed_tickets=len(records), complete_dataset=complete,
        threshold_ms=threshold_ms, required_fraction=required_fraction,
        required_within_target=math.ceil(required_fraction * expected), within_target=within,
        within_target_fraction=within / len(records) if records else 0.0,
        latency_target_met=target_met, fallback_count=fallbacks,
        successful_predictions=len(records) - fallbacks,
        successful_performance_verified=target_met and fallbacks == 0,
        p95_latency_ms=latencies[math.ceil(.95 * len(latencies)) - 1] if latencies else None,
        max_latency_ms=max(latencies) if latencies else None,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else None,
        cost_known_tickets=len(known_cost), unknown_cost_tickets=len(records) - len(known_cost),
        observed_cost_usd=sum(known_cost),
        total_cost_usd=sum(known_cost) if len(known_cost) == len(records) else None,
        input_tokens=sum(record.telemetry.input_tokens for record in records),
        output_tokens=sum(record.telemetry.output_tokens for record in records),
    )
