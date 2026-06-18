"""Fixed regression cases for fast targeted evaluation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from src.evaluation import AnswerScorer
from src.llm import ConvFinQAAgent
from src.models import ConvFinQARecord, DialogueTurn, EvaluationResult


@dataclass(frozen=True)
class RegressionCase:
    """One targeted regression case."""

    record_id: str
    turn_index: int
    rationale: str


REGRESSION_CASES = [
    RegressionCase(
        record_id="Single_JKHY/2009/page_28.pdf-3",
        turn_index=4,
        rationale="Follow-up percentage change with prior numeric values.",
    ),
    RegressionCase(
        record_id="Single_MRO/2007/page_134.pdf-1",
        turn_index=5,
        rationale="Ratio wording that can be confused with percent-change.",
    ),
    RegressionCase(
        record_id="Double_HII/2017/page_104.pdf",
        turn_index=1,
        rationale="Subtraction direction across years.",
    ),
    RegressionCase(
        record_id="Double_HII/2017/page_104.pdf",
        turn_index=4,
        rationale="Later-turn percentage change after context shift.",
    ),
    RegressionCase(
        record_id="Single_DVN/2007/page_58.pdf-3",
        turn_index=1,
        rationale="Division plan must have exactly two operands.",
    ),
    RegressionCase(
        record_id="Single_DVN/2007/page_58.pdf-3",
        turn_index=2,
        rationale="Percentage scaling after prior ratio answer.",
    ),
    RegressionCase(
        record_id="Double_PM/2015/page_127.pdf",
        turn_index=5,
        rationale="Increase wording and subtraction direction in later turns.",
    ),
    RegressionCase(
        record_id="Single_ETFC/2014/page_26.pdf-1",
        turn_index=3,
        rationale="Scale interpretation for change over 100.",
    ),
    RegressionCase(
        record_id="Single_BLL/2007/page_47.pdf-1",
        turn_index=5,
        rationale="Aggregation over prior selected values.",
    ),
    RegressionCase(
        record_id="Double_PNC/2013/page_207.pdf",
        turn_index=2,
        rationale="Textual comparison question, not numeric calculation.",
    ),
]


class RegressionEvaluator:
    """Evaluate a fixed set of high-signal turns."""

    def __init__(
        self,
        agent: ConvFinQAAgent,
        scorer: AnswerScorer | None = None,
        turn_timeout_seconds: float = 45.0,
    ) -> None:
        self.agent = agent
        self.scorer = scorer or AnswerScorer()
        self.turn_timeout_seconds = turn_timeout_seconds

    async def evaluate_cases(
        self,
        records_by_id: dict[str, ConvFinQARecord],
        cases: list[RegressionCase] | None = None,
        use_gold_history: bool = True,
    ) -> list[EvaluationResult]:
        """Evaluate targeted cases."""
        selected_cases = cases or REGRESSION_CASES
        results: list[EvaluationResult] = []
        for case in selected_cases:
            record = records_by_id[case.record_id]
            results.append(
                await self._evaluate_case(
                    record=record,
                    case=case,
                    use_gold_history=use_gold_history,
                )
            )
        return results

    async def _evaluate_case(
        self,
        record: ConvFinQARecord,
        case: RegressionCase,
        use_gold_history: bool,
    ) -> EvaluationResult:
        turn_offset = case.turn_index - 1
        history = self._build_history(record=record, turn_offset=turn_offset, use_gold_history=use_gold_history)
        question = record.dialogue.conv_questions[turn_offset]
        gold = record.dialogue.executed_answers[turn_offset]
        answer = None
        operation = None
        confidence = None
        review_notes: list[str] = []
        critic_notes: list[str] = []
        repair_notes: list[str] = []
        latency_ms = None
        trace = None
        try:
            answer = await asyncio.wait_for(
                self.agent.answer(record=record, question=question, history=history),
                timeout=self.turn_timeout_seconds,
            )
            predicted = answer.numeric_answer if answer.numeric_answer is not None else answer.answer
            answer_text = answer.answer
            explanation = f"{answer.explanation} Regression rationale: {case.rationale}"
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
            explanation = f"{type(exc).__name__}: {exc}. Regression rationale: {case.rationale}"

        error_category = self.scorer.categorize(predicted, gold, explanation)
        return EvaluationResult(
            record_id=record.id,
            split="regression",
            turn_index=case.turn_index,
            question=question,
            gold_answer=gold,
            predicted_answer=answer_text,
            predicted_numeric=predicted if isinstance(predicted, int | float) else None,
            is_correct=self.scorer.is_correct(predicted, gold),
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

    def _build_history(
        self,
        record: ConvFinQARecord,
        turn_offset: int,
        use_gold_history: bool,
    ) -> list[DialogueTurn]:
        history: list[DialogueTurn] = []
        for idx in range(turn_offset):
            answer = (
                f"{record.dialogue.conv_answers[idx]} "
                f"(raw numeric: {record.dialogue.executed_answers[idx]})"
                if use_gold_history
                else ""
            )
            history.append(
                DialogueTurn(question=record.dialogue.conv_questions[idx], answer=answer)
            )
        return history
