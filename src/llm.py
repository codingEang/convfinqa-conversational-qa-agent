"""LLM-backed and local reasoning backends."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from abc import ABC, abstractmethod
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from dotenv import load_dotenv

from src.calculator import CalculationError, FinancialCalculator
from src.context import ContextPacker
from src.models import (
    AgentAnswer,
    CalculationPlan,
    ConvFinQARecord,
    DialogueTurn,
    EvidenceValue,
    LLMCallTrace,
    Operation,
    PlanCritique,
    ReasoningPlan,
    RuntimeTrace,
)
from src.plan_review import PlanReviewer

SYSTEM_PROMPT = """You are a financial QA agent for ConvFinQA.
Resolve conversational references using previous turns, select values only from the provided document/table, and create a typed calculation plan.
Do not output code or symbolic expression strings. Use the JSON schema exactly.
Prefer deterministic arithmetic via the calculation plan. Keep notes concise.
If the answer is a lookup, set operation to "none" and put the selected numeric value in operands when possible.

Operation semantics:
- Use "subtract" for direct changes/differences. Preserve direction: "between 2016 and 2017" usually means 2017 minus 2016 unless the wording says otherwise.
- Use "ratio" or "divide" for "how much does X represent in relation to Y", "what portion", and "what percentage of". If the question asks for a percentage, set display_as_percentage=true.
- Use "percent_change" only for change over a base period: (new_value - old_value) / old_value.
- If a previous answer is a change amount and the current question asks how much that change represents in relation to a base, use ratio(change_amount, base), not percent_change(change_amount, base).
- Preserve numeric scale in operands: if source text says 18%, use 0.18 as the operand unless the requested final answer should be explicitly formatted with a percent sign.
- For "change over 100" or "per 100" wording, prefer raw ratio scale unless the question explicitly asks for a displayed percent sign.
- Treat prior answers shown with a percent sign as display formatting; use raw numeric values from history when provided.
"""

REPAIR_PROMPT = """The previous structured calculation plan could not be executed by the deterministic calculator.
Return a corrected ReasoningPlan using the same source context. Keep the resolved question and evidence grounded in the provided document/table/history.
Fix only the calculation operation, operands, percentage display flag, or evidence values needed to make the plan executable and answer the question.
"""

CRITIC_PROMPT = """Review the proposed ReasoningPlan before deterministic execution.
Check whether the evidence, operation, operands, percentage-display flag, and prior-turn references answer the current question.
Return "accept" when the plan is consistent. Return "revise" only for a concrete, high-confidence correction.
Do not invent source values. If revising operands, provide the complete corrected operand list.
"""


class ReasoningBackend(ABC):
    """Backend interface for generating a structured reasoning plan."""

    @abstractmethod
    async def make_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> ReasoningPlan:
        """Return a structured reasoning plan."""

    async def repair_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        failed_plan: ReasoningPlan,
        error_message: str,
    ) -> ReasoningPlan | None:
        """Return a repaired plan when supported by the backend."""
        del record, question, history, failed_plan, error_message
        return None

    async def critique_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        plan: ReasoningPlan,
    ) -> PlanCritique | None:
        """Return a structured critique when supported by the backend."""
        del record, question, history, plan
        return None

    def reset_trace(self) -> None:
        """Reset backend-local trace state for the current task."""
        return None

    def collect_trace(self) -> RuntimeTrace | None:
        """Return backend trace state for the current task."""
        return None


class OpenAIReasoningBackend(ReasoningBackend):
    """Responses API backend with JSON-schema structured output."""

    def __init__(self, model: str, packer: ContextPacker | None = None) -> None:
        self.model = model
        self.packer = packer or ContextPacker()
        self._trace_events: ContextVar[tuple[LLMCallTrace, ...]] = ContextVar(
            f"openai_trace_events_{id(self)}",
            default=(),
        )

    async def make_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> ReasoningPlan:
        """Call the Responses API and parse the structured plan."""
        load_dotenv()
        if importlib.util.find_spec("openai") is None:
            raise RuntimeError(
                "The OpenAI SDK is not installed. Run `uv sync` after installing dependencies."
            )

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for the OpenAI backend")

        context = self.packer.pack(record=record, question=question, history=history)
        return await self._parse_plan(
            stage="plan",
            input_messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context},
            ]
        )

    async def repair_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        failed_plan: ReasoningPlan,
        error_message: str,
    ) -> ReasoningPlan | None:
        """Ask the model to repair a calculator-rejected plan."""
        load_dotenv()
        context = self.packer.pack(record=record, question=question, history=history)
        repair_context = "\n\n".join(
            [
                context,
                "Failed ReasoningPlan:",
                failed_plan.model_dump_json(indent=2),
                f"Calculator error:\n{error_message}",
            ]
        )
        return await self._parse_plan(
            stage="repair",
            input_messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "system", "content": REPAIR_PROMPT},
                {"role": "user", "content": repair_context},
            ]
        )

    async def critique_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        plan: ReasoningPlan,
    ) -> PlanCritique | None:
        """Ask the model to critique a proposed plan."""
        load_dotenv()
        context = self.packer.pack(record=record, question=question, history=history)
        critic_context = "\n\n".join(
            [
                context,
                "Proposed ReasoningPlan:",
                plan.model_dump_json(indent=2),
            ]
        )
        return await self._parse_critique(
            input_messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "system", "content": CRITIC_PROMPT},
                {"role": "user", "content": critic_context},
            ]
        )

    def reset_trace(self) -> None:
        """Reset per-task trace events."""
        self._trace_events.set(())

    def collect_trace(self) -> RuntimeTrace:
        """Aggregate per-task trace events."""
        calls = list(self._trace_events.get())
        trace = RuntimeTrace(model=self.model, calls=calls)
        for call in calls:
            if call.stage == "plan":
                trace.plan_calls += 1
            elif call.stage == "repair":
                trace.repair_calls += 1
            elif call.stage == "critic":
                trace.critic_calls += 1
            elif call.stage == "judge":
                trace.judge_calls += 1
            trace.input_tokens += call.input_tokens or 0
            trace.output_tokens += call.output_tokens or 0
            trace.total_tokens += call.total_tokens or 0
        return trace

    async def _parse_plan(
        self, input_messages: list[Any], stage: str
    ) -> ReasoningPlan:
        """Parse a ReasoningPlan from the Responses API."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI()
        started_at = time.perf_counter()
        response = await client.responses.parse(
            model=self.model,
            input=input_messages,
            text_format=ReasoningPlan,
        )
        self._record_trace(stage=stage, response=response, started_at=started_at)
        if response.output_parsed is None:
            raise RuntimeError("OpenAI response did not contain a parsed reasoning plan")
        return response.output_parsed

    async def _parse_critique(self, input_messages: list[Any]) -> PlanCritique:
        """Parse a PlanCritique from the Responses API."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI()
        started_at = time.perf_counter()
        response = await client.responses.parse(
            model=self.model,
            input=input_messages,
            text_format=PlanCritique,
        )
        self._record_trace(stage="critic", response=response, started_at=started_at)
        if response.output_parsed is None:
            raise RuntimeError("OpenAI response did not contain a parsed plan critique")
        return response.output_parsed

    def _record_trace(self, stage: str, response: Any, started_at: float) -> None:
        """Record token and latency metadata from one Responses API call."""
        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        usage = getattr(response, "usage", None)
        input_tokens = self._usage_value(usage, "input_tokens")
        output_tokens = self._usage_value(usage, "output_tokens")
        total_tokens = self._usage_value(usage, "total_tokens")
        if total_tokens is None and (input_tokens is not None or output_tokens is not None):
            total_tokens = (input_tokens or 0) + (output_tokens or 0)
        event = LLMCallTrace(
            stage=stage,  # type: ignore[arg-type]
            model=self.model,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )
        self._trace_events.set((*self._trace_events.get(), event))

    def _usage_value(self, usage: Any, key: str) -> int | None:
        if usage is None:
            return None
        value = getattr(usage, key, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(key)
        return int(value) if isinstance(value, int) else None


class HeuristicReasoningBackend(ReasoningBackend):
    """Small local baseline for demos and tests when no API key is available."""

    async def make_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> ReasoningPlan:
        """Resolve simple lookup and difference questions from table values."""
        del history
        lowered = question.lower()
        year = self._find_year(lowered, record)
        column, value = self._find_column_value(lowered, record, year)

        if value is None:
            return ReasoningPlan(
                resolved_question=question,
                answer_kind="unknown",
                evidence=[],
                calculation=CalculationPlan(
                    operation=Operation.NONE,
                    operands=[],
                    rationale="No matching table value found by the local baseline.",
                ),
                confidence=0.05,
                notes="Heuristic backend is intentionally limited.",
            )

        evidence = [
            EvidenceValue(
                label=f"{column or 'matched value'} for {year or 'matched row'}",
                value=value,
                source=f"table row={year}; column={column}",
            )
        ]
        return ReasoningPlan(
            resolved_question=question,
            answer_kind="lookup",
            evidence=evidence,
            calculation=CalculationPlan(
                operation=Operation.NONE,
                operands=[float(value)] if isinstance(value, int | float) else [],
                rationale="Direct table lookup.",
            ),
            confidence=0.4,
            notes="Local heuristic baseline; use OpenAI backend for API-backed evaluation.",
        )

    def _find_year(self, lowered_question: str, record: ConvFinQARecord) -> str | None:
        years = re.findall(r"\b(?:19|20)\d{2}\b", lowered_question)
        if not years:
            return None
        wanted = years[-1]
        for row_name in record.doc.table:
            if wanted in row_name:
                return row_name
        return None

    def _find_column_value(
        self,
        lowered_question: str,
        record: ConvFinQARecord,
        row_name: str | None,
    ) -> tuple[str | None, float | str | None]:
        rows = (
            [(row_name, record.doc.table[row_name])]
            if row_name and row_name in record.doc.table
            else list(record.doc.table.items())
        )
        best: tuple[str | None, float | str | None, int] = (None, None, -1)
        tokens = set(re.findall(r"[a-zA-Z]+", lowered_question))
        for _, values in rows:
            for column, value in values.items():
                column_tokens = set(re.findall(r"[a-zA-Z]+", column.lower()))
                score = len(tokens & column_tokens)
                if score > best[2]:
                    best = (column, value, score)
        return best[0], best[1]


class ConvFinQAAgent:
    """Conversation-aware financial QA agent."""

    def __init__(
        self,
        backend: ReasoningBackend,
        calculator: FinancialCalculator | None = None,
        reviewer: PlanReviewer | None = None,
        max_repair_attempts: int = 1,
        use_llm_critic: bool = False,
    ) -> None:
        self.backend = backend
        self.calculator = calculator or FinancialCalculator()
        self.reviewer = reviewer or PlanReviewer()
        self.max_repair_attempts = max_repair_attempts
        self.use_llm_critic = use_llm_critic

    async def answer(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> AgentAnswer:
        """Answer one user question against a record and dialogue history."""
        started_at = time.perf_counter()
        self.backend.reset_trace()
        plan = await self.backend.make_plan(record=record, question=question, history=history)
        plan, review_notes = self.reviewer.review(question=question, plan=plan)
        critic_notes: list[str] = []
        if self.use_llm_critic:
            plan, critic_notes = await self._critique_plan(
                record=record,
                question=question,
                history=history,
                plan=plan,
            )
        repair_notes: list[str] = []
        repair_attempts = 0
        while True:
            try:
                numeric_answer = self.calculator.compute(plan.calculation)
                break
            except CalculationError as exc:
                if repair_attempts >= self.max_repair_attempts:
                    raise
                repair_attempts += 1
                repaired_plan = await self.backend.repair_plan(
                    record=record,
                    question=question,
                    history=history,
                    failed_plan=plan,
                    error_message=str(exc),
                )
                if repaired_plan is None:
                    raise
                plan, new_review_notes = self.reviewer.review(
                    question=question, plan=repaired_plan
                )
                review_notes.extend(new_review_notes)
                if self.use_llm_critic:
                    plan, new_critic_notes = await self._critique_plan(
                        record=record,
                        question=question,
                        history=history,
                        plan=plan,
                    )
                    critic_notes.extend(new_critic_notes)
                repair_notes.append(f"Repaired calculation plan after error: {exc}")
        if numeric_answer is None and plan.evidence:
            value = plan.evidence[0].value
            answer = self.calculator.format_answer(value)
        else:
            answer = self.calculator.format_answer(
                numeric_answer, plan.calculation.display_as_percentage
            )
        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        trace = self.backend.collect_trace()
        explanation = self._build_explanation(
            plan, answer, review_notes + critic_notes + repair_notes
        )
        return AgentAnswer(
            answer=answer,
            numeric_answer=numeric_answer,
            reasoning_plan=plan,
            explanation=explanation,
            review_notes=review_notes,
            critic_notes=critic_notes,
            repair_notes=repair_notes,
            latency_ms=latency_ms,
            trace=trace,
        )

    def history_answer(self, answer: AgentAnswer) -> str:
        """Format an answer for future dialogue context."""
        if answer.numeric_answer is None:
            return answer.answer
        return f"{answer.answer} (raw numeric: {answer.numeric_answer})"

    def _build_explanation(
        self, plan: ReasoningPlan, answer: str, review_notes: list[str]
    ) -> str:
        sources = "; ".join(item.source for item in plan.evidence) or "no explicit source"
        review_text = f" Review: {'; '.join(review_notes)}." if review_notes else ""
        return (
            f"{plan.resolved_question} -> {answer}. "
            f"Operation: {plan.calculation.operation.value}. Evidence: {sources}."
            f"{review_text}"
        )

    async def _critique_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        plan: ReasoningPlan,
    ) -> tuple[ReasoningPlan, list[str]]:
        """Run an optional model critic and apply conservative corrections."""
        critique = await self.backend.critique_plan(
            record=record,
            question=question,
            history=history,
            plan=plan,
        )
        if critique is None:
            return plan, ["LLM critic requested but backend does not support critique."]
        notes = [
            f"Critic verdict={critique.verdict}; confidence={critique.confidence:.2f}; {critique.notes}"
        ]
        notes.extend(critique.issues)
        if critique.verdict != "revise" or critique.confidence < 0.75:
            return plan, notes

        revised = deepcopy(plan)
        if critique.corrected_operation is not None:
            revised.calculation.operation = critique.corrected_operation
        if critique.corrected_operands:
            revised.calculation.operands = critique.corrected_operands
        if critique.corrected_display_as_percentage is not None:
            revised.calculation.display_as_percentage = (
                critique.corrected_display_as_percentage
            )
        revised.calculation.rationale = (
            revised.calculation.rationale
            + f" | LLM critic revision: {critique.notes}"
        )
        return revised, notes


def backend_from_name(name: str, model: str) -> ReasoningBackend:
    """Factory for CLI backend selection."""
    normalized = name.lower()
    if normalized == "openai":
        return OpenAIReasoningBackend(model=model)
    if normalized == "heuristic":
        return HeuristicReasoningBackend()
    raise ValueError(f"Unknown backend {name!r}; expected 'openai' or 'heuristic'")


def pretty_json(data: dict[str, Any]) -> str:
    """Return deterministic pretty JSON for CLI output."""
    return json.dumps(data, indent=2, sort_keys=True)
