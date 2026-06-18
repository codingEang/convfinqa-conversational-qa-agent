"""Evaluation utilities for ConvFinQA agents."""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from collections.abc import Callable

from src.llm import ConvFinQAAgent
from src.models import ConvFinQARecord, DialogueTurn, EvaluationResult


class AnswerScorer:
    """Score model answers against ConvFinQA executed answers."""

    def __init__(self, absolute_tolerance: float = 1e-3, relative_tolerance: float = 1e-3) -> None:
        self.absolute_tolerance = absolute_tolerance
        self.relative_tolerance = relative_tolerance

    def is_correct(self, predicted: float | str | None, gold: float | str) -> bool:
        """Return whether a predicted value matches gold."""
        if isinstance(gold, str):
            return str(predicted).strip().lower() == gold.strip().lower()
        numeric_predicted = self._to_float(predicted)
        if numeric_predicted is None:
            return False
        return math.isclose(
            numeric_predicted,
            float(gold),
            rel_tol=self.relative_tolerance,
            abs_tol=self.absolute_tolerance,
        )

    def categorize(
        self,
        predicted: float | str | None,
        gold: float | str,
        explanation: str,
    ) -> str:
        """Assign a coarse error category for reporting."""
        if self.is_correct(predicted, gold):
            return "correct"
        if predicted is None:
            return "no_numeric_answer"
        if "divide by zero" in explanation.lower():
            return "calculation_error"
        numeric_predicted = self._to_float(predicted)
        if isinstance(gold, float | int) and numeric_predicted is not None:
            if math.isclose(numeric_predicted * 100, float(gold), rel_tol=1e-3, abs_tol=1e-3):
                return "percentage_scale"
            if math.isclose(numeric_predicted / 100, float(gold), rel_tol=1e-3, abs_tol=1e-3):
                return "percentage_scale"
            return "wrong_value_or_operation"
        return "format_or_text_mismatch"

    def categorize_fine(
        self,
        predicted: float | str | None,
        gold: float | str,
        explanation: str,
        question: str,
        operation: str | None = None,
    ) -> str:
        """Assign a more actionable error category for iteration."""
        coarse = self.categorize(predicted, gold, explanation)
        if coarse == "correct":
            return "correct"
        if coarse in {
            "no_numeric_answer",
            "calculation_error",
            "format_or_text_mismatch",
            "percentage_scale",
        }:
            return coarse

        numeric_predicted = self._to_float(predicted)
        question_text = question.lower()
        if isinstance(gold, float | int) and numeric_predicted is not None:
            gold_float = float(gold)
            if math.isclose(numeric_predicted, -gold_float, rel_tol=1e-3, abs_tol=1e-3):
                return "direction_sign_error"
            if (
                numeric_predicted != 0
                and math.isclose(1 / numeric_predicted, gold_float, rel_tol=1e-3, abs_tol=1e-3)
            ):
                return "inverse_ratio_error"
            if re.search(r"\b(total|sum|combined|altogether)\b", question_text):
                return "aggregation_error"
            if re.search(r"\b(increase|decrease|change|difference|from|between)\b", question_text):
                return "direction_or_delta_error"
            if re.search(r"\b(percent|percentage|portion|represent|ratio)\b|%", question_text):
                return "ratio_or_percentage_semantics"
            if operation == "none":
                return "source_value_selection_error"
        return "source_value_or_operation_error"

    def _to_float(self, value: float | str | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, int | float):
            return float(value)
        match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
        if not match:
            return None
        parsed = float(match.group())
        return parsed / 100 if "%" in value else parsed


class Evaluator:
    """Run sequential dialogue evaluation against an agent."""

    def __init__(
        self,
        agent: ConvFinQAAgent,
        scorer: AnswerScorer | None = None,
        turn_timeout_seconds: float = 45.0,
    ) -> None:
        self.agent = agent
        self.scorer = scorer or AnswerScorer()
        self.turn_timeout_seconds = turn_timeout_seconds

    async def evaluate_record(
        self,
        record: ConvFinQARecord,
        split: str,
        use_gold_history: bool = False,
    ) -> list[EvaluationResult]:
        """Evaluate all turns in one record sequentially."""
        results: list[EvaluationResult] = []
        history: list[DialogueTurn] = []
        dialogue = record.dialogue

        for turn_index, question in enumerate(dialogue.conv_questions):
            gold = dialogue.executed_answers[turn_index]
            answer = None
            operation = None
            confidence = None
            review_notes: list[str] = []
            repair_notes: list[str] = []
            critic_notes: list[str] = []
            latency_ms = None
            trace = None
            try:
                answer = await asyncio.wait_for(
                    self.agent.answer(record=record, question=question, history=history),
                    timeout=self.turn_timeout_seconds,
                )
                predicted = answer.numeric_answer if answer.numeric_answer is not None else answer.answer
                explanation = answer.explanation
                operation = answer.reasoning_plan.calculation.operation.value
                confidence = answer.reasoning_plan.confidence
                review_notes = answer.review_notes
                critic_notes = answer.critic_notes
                repair_notes = answer.repair_notes
                latency_ms = answer.latency_ms
                trace = answer.trace
            except Exception as exc:
                predicted = None
                answer_text = ""
                explanation = f"{type(exc).__name__}: {exc}"
            else:
                answer_text = answer.answer

            is_correct = self.scorer.is_correct(predicted, gold)
            error_category = self.scorer.categorize(predicted, gold, explanation)
            results.append(
                EvaluationResult(
                    record_id=record.id,
                    split=split,
                    turn_index=turn_index + 1,
                    question=question,
                    gold_answer=gold,
                    predicted_answer=answer_text,
                    predicted_numeric=predicted if isinstance(predicted, int | float) else None,
                    is_correct=is_correct,
                    error_category=error_category,
                    fine_error_category=self.scorer.categorize_fine(
                        predicted=predicted,
                        gold=gold,
                        explanation=explanation,
                        question=question,
                        operation=operation,
                    ),
                    explanation=explanation,
                    operation=operation,
                    confidence=confidence,
                    review_notes=review_notes,
                    critic_notes=critic_notes,
                    repair_notes=repair_notes,
                    latency_ms=latency_ms,
                    trace=trace,
                )
            )
            if use_gold_history:
                next_answer = (
                    f"{dialogue.conv_answers[turn_index]} "
                    f"(raw numeric: {dialogue.executed_answers[turn_index]})"
                )
            elif answer is not None:
                next_answer = self.agent.history_answer(answer)
            else:
                next_answer = answer_text
            history.append(DialogueTurn(question=question, answer=next_answer))

        return results

    async def evaluate_records(
        self,
        records: list[ConvFinQARecord],
        split: str,
        limit: int | None = None,
        concurrency: int = 3,
        use_gold_history: bool = False,
        progress_callback: Callable[[int, int, ConvFinQARecord, list[EvaluationResult]], None] | None = None,
    ) -> list[EvaluationResult]:
        """Evaluate multiple records with bounded concurrency."""
        selected = records[:limit] if limit else records
        semaphore = asyncio.Semaphore(concurrency)
        completed = 0

        async def run(record: ConvFinQARecord) -> list[EvaluationResult]:
            nonlocal completed
            async with semaphore:
                results = await self.evaluate_record(
                    record=record,
                    split=split,
                    use_gold_history=use_gold_history,
                )
            completed += 1
            if progress_callback:
                progress_callback(completed, len(selected), record, results)
            return results

        nested = await asyncio.gather(*(run(record) for record in selected))
        return [item for group in nested for item in group]


def summarize_results(results: list[EvaluationResult]) -> dict[str, object]:
    """Summarize evaluation results for CLI/reporting."""
    total = len(results)
    correct = sum(result.is_correct for result in results)
    by_turn: Counter[int] = Counter()
    correct_by_turn: Counter[int] = Counter()
    errors: Counter[str] = Counter()
    fine_errors: Counter[str] = Counter()
    trace_totals: Counter[str] = Counter()
    for result in results:
        by_turn[result.turn_index] += 1
        if result.is_correct:
            correct_by_turn[result.turn_index] += 1
        errors[result.error_category] += 1
        fine_errors[result.fine_error_category or result.error_category] += 1
        if result.trace:
            trace_totals["plan_calls"] += result.trace.plan_calls
            trace_totals["repair_calls"] += result.trace.repair_calls
            trace_totals["critic_calls"] += result.trace.critic_calls
            trace_totals["judge_calls"] += result.trace.judge_calls
            trace_totals["input_tokens"] += result.trace.input_tokens
            trace_totals["output_tokens"] += result.trace.output_tokens
            trace_totals["total_tokens"] += result.trace.total_tokens
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "accuracy_by_turn": {
            turn: round(correct_by_turn[turn] / count, 4)
            for turn, count in sorted(by_turn.items())
        },
        "error_categories": dict(errors.most_common()),
        "fine_error_categories": dict(fine_errors.most_common()),
        "trace_totals": dict(trace_totals),
    }
