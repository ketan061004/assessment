"""Typed contracts based on data/schema plus documented semantic rules."""

from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_serializer, model_validator

Module = Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
Score = Annotated[float, Field(ge=0, le=1)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class TicketInput(Contract):
    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: str
    client_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3", "P4"] = Field(default=None)  # omission allowed; explicit null rejected
    module: str | None = None
    attachments_text: str | None = None

    @model_serializer(mode="wrap")
    def serialize_ticket(self, handler):
        result = handler(self)
        if "priority" not in self.model_fields_set:
            result.pop("priority", None)
        return result

    @field_validator("created_at")
    @classmethod
    def valid_timestamp(cls, value: str) -> str:
        if "T" not in value and "t" not in value:
            raise ValueError("created_at must be an RFC 3339 date-time")
        TypeAdapter(AwareDatetime).validate_python(value)
        return value


class PredictionPart(BaseModel):
    # The supplied prediction schema permits additional properties.
    model_config = ConfigDict(strict=True, extra="allow", allow_inf_nan=False)


class Solvability(PredictionPart):
    value: bool
    confidence: Score
    reason: str = Field(max_length=400)


class Clarity(PredictionPart):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None

    @model_validator(mode="after")
    def require_rewrite(self):
        if not self.is_clear and not (self.suggested_rewrite or "").strip():
            raise ValueError("Unclear tickets require a suggested rewrite")
        return self


class Classification(PredictionPart):
    module: Module


class Solution(PredictionPart):
    summary: str
    steps: list[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(PredictionPart):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = Field(default_factory=list)


class Citation(PredictionPart):
    id: str
    source_type: Literal["ticket", "module_note"] = Field(default=None)
    relevance: Score = Field(default=None)
    quote: str | None = Field(default=None, max_length=500)

    @model_serializer(mode="wrap")
    def serialize_citation(self, handler):
        result = handler(self)
        for name in ("source_type", "relevance"):
            if name not in self.model_fields_set:
                result.pop(name, None)
        return result


class Telemetry(PredictionPart):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


class Prediction(PredictionPart):
    ticket_id: str
    solvable_by_ai: Solvability
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Solution | None
    technical_solution: TechnicalSolution | None
    citations: list[Citation]
    confidence: Score
    telemetry: Telemetry
    similar_ticket_ids: list[str] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent_visibility(self):
        if self.solution is None and self.visibility != "manual":
            raise ValueError("Only manual predictions may omit the public solution")
        if not self.requires_technical_team and self.technical_solution is not None:
            raise ValueError("Nontechnical predictions cannot contain a technical solution")
        if self.requires_technical_team and self.visibility != "technical_restricted":
            raise ValueError("Developer-required predictions must be technical_restricted")
        if self.visibility == "technical_restricted" and not self.requires_technical_team:
            raise ValueError("technical_restricted requires developer routing")
        if not self.solvable_by_ai.value and self.visibility != "manual":
            raise ValueError("Out-of-scope predictions require manual handling")
        return self


class PastTicket(TicketInput):
    root_cause: str
    solution: str
    resolution_steps: list[str]
    error_codes: list[str]
    config_keys: list[str]
    resolved_by_role: Literal["functional", "support", "developer"]
    time_to_resolve_hours: float


class ModuleNote(Contract):
    id: str
    module: Module
    text: str


class EvaluationGold(Contract):
    solvable_by_ai: bool
    is_clear: bool
    module: Module
    requires_technical_team: bool
    relevant_source_ids: list[str]
    reference_solution: str


class EvaluationCase(Contract):
    input: TicketInput
    gold: EvaluationGold


class Metrics(Contract):
    solvability_accuracy: Score
    clarity_f1: Score
    technical_routing_f1: Score
    citation_hit_rate: Score
    avg_cost_usd_per_ticket: float = Field(ge=0)


class SubmissionMetrics(Contract):
    schema_version: Literal["1.0"]
    candidate_name: str
    dataset: str
    n_tickets: int = Field(ge=1)
    metrics: Metrics
