"""Typed models for ConvFinQA records and agent outputs."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

Scalar = float | int | str


class Document(BaseModel):
    """Financial document with surrounding text and a cleaned table."""

    pre_text: str
    post_text: str
    table: dict[str, dict[str, Scalar]]


class Dialogue(BaseModel):
    """Gold dialogue fields from the cleaned ConvFinQA dataset."""

    conv_questions: list[str]
    conv_answers: list[str]
    turn_program: list[str]
    executed_answers: list[float | str]
    qa_split: list[bool]


class Features(BaseModel):
    """Convenience features supplied with the cleaned dataset."""

    num_dialogue_turns: int
    has_type2_question: bool
    has_duplicate_columns: bool
    has_non_numeric_values: bool


class ConvFinQARecord(BaseModel):
    """One ConvFinQA conversation."""

    id: str
    doc: Document
    dialogue: Dialogue
    features: Features


class DialogueTurn(BaseModel):
    """Runtime dialogue state passed between turns."""

    question: str
    answer: str


class EvidenceValue(BaseModel):
    """A numeric or textual value selected from the source document."""

    label: str = Field(description="Human-readable metric, entity, and period.")
    value: float | str = Field(description="Selected source value.")
    source: str = Field(description="Short citation: table row/column or text span.")


class Operation(StrEnum):
    """Supported deterministic calculator operations."""

    NONE = "none"
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    PERCENT_CHANGE = "percent_change"
    RATIO = "ratio"
    AVERAGE = "average"


class CalculationPlan(BaseModel):
    """Structured tool input for deterministic calculation."""

    operation: Operation
    operands: list[float] = Field(default_factory=list)
    display_as_percentage: bool = False
    rationale: str = Field(
        description="Short explanation of why this operation answers the question."
    )


class ReasoningPlan(BaseModel):
    """Structured model output before deterministic calculation."""

    resolved_question: str = Field(
        description="Standalone version of the user question after resolving references."
    )
    answer_kind: Literal["lookup", "calculation", "text", "unknown"]
    referenced_turns: list[int] = Field(
        default_factory=list,
        description="1-based previous turn numbers used to resolve the question.",
    )
    evidence: list[EvidenceValue] = Field(default_factory=list)
    calculation: CalculationPlan
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = Field(description="Concise uncertainty or assumption notes.")


class PlanCritique(BaseModel):
    """Structured critic output for a proposed reasoning plan."""

    verdict: Literal["accept", "revise"]
    issues: list[str] = Field(default_factory=list)
    corrected_operation: Operation | None = None
    corrected_operands: list[float] = Field(default_factory=list)
    corrected_display_as_percentage: bool | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = Field(description="Concise explanation of the critique.")


class LLMCallTrace(BaseModel):
    """Observability details for one model call."""

    stage: Literal["plan", "repair", "critic", "judge"]
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class RuntimeTrace(BaseModel):
    """Aggregated runtime trace for one agent answer."""

    model: str | None = None
    plan_calls: int = 0
    repair_calls: int = 0
    critic_calls: int = 0
    judge_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls: list[LLMCallTrace] = Field(default_factory=list)


class AgentAnswer(BaseModel):
    """Final answer returned by the ConvFinQA agent."""

    answer: str
    numeric_answer: float | None = None
    reasoning_plan: ReasoningPlan
    explanation: str
    review_notes: list[str] = Field(default_factory=list)
    critic_notes: list[str] = Field(default_factory=list)
    repair_notes: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    trace: RuntimeTrace | None = None


class EvaluationResult(BaseModel):
    """Per-turn evaluation result."""

    record_id: str
    split: str
    turn_index: int
    question: str
    gold_answer: float | str
    predicted_answer: str
    predicted_numeric: float | None
    is_correct: bool
    error_category: str
    fine_error_category: str | None = None
    explanation: str
    operation: str | None = None
    confidence: float | None = None
    review_notes: list[str] = Field(default_factory=list)
    critic_notes: list[str] = Field(default_factory=list)
    repair_notes: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    trace: RuntimeTrace | None = None


class FaithfulnessJudgment(BaseModel):
    """LLM-as-judge output for explanation quality."""

    record_id: str
    turn_index: int
    verdict: Literal["faithful", "partially_faithful", "unfaithful", "insufficient_context"]
    evidence_grounding_score: int = Field(ge=1, le=5)
    arithmetic_explanation_score: int = Field(ge=1, le=5)
    prior_turn_usage_score: int = Field(ge=1, le=5)
    issues: list[str] = Field(default_factory=list)
    rationale: str
