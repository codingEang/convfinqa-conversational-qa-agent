"""LLM-as-judge utilities for explanation faithfulness."""

from __future__ import annotations

import importlib.util
import os
from collections import Counter

from dotenv import load_dotenv

from src.context import ContextPacker
from src.data import ConvFinQADataset
from src.models import DialogueTurn, EvaluationResult, FaithfulnessJudgment

JUDGE_PROMPT = """You are judging explanation faithfulness for a financial QA system.
Use only the provided source context and evaluation row.
Judge whether the explanation is grounded in the document/table/history, whether the arithmetic explanation matches the prediction, and whether prior turns were used appropriately.
Do not judge whether the prediction equals gold as the main criterion; this judgment is about faithfulness of the explanation to the shown evidence and computation.
Return the structured schema exactly.
"""


class LLMJudge:
    """Run structured LLM judgments over evaluation rows."""

    def __init__(
        self,
        model: str,
        dataset: ConvFinQADataset,
        packer: ContextPacker | None = None,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.packer = packer or ContextPacker()

    async def judge_results(
        self,
        results: list[EvaluationResult],
        limit: int = 20,
    ) -> list[FaithfulnessJudgment]:
        """Judge a balanced sample of failures and correct rows."""
        selected = self._select_rows(results=results, limit=limit)
        judgments: list[FaithfulnessJudgment] = []
        for result in selected:
            judgments.append(await self.judge_result(result))
        return judgments

    async def judge_result(self, result: EvaluationResult) -> FaithfulnessJudgment:
        """Judge one evaluation result."""
        load_dotenv()
        if importlib.util.find_spec("openai") is None:
            raise RuntimeError(
                "The OpenAI SDK is not installed. Run `uv sync` after installing dependencies."
            )
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for LLM judging")

        from openai import AsyncOpenAI

        split_record = self.dataset.get(result.record_id)
        record = split_record.record
        history = self._gold_history(record_id=result.record_id, turn_index=result.turn_index)
        source_context = self.packer.pack(
            record=record,
            question=result.question,
            history=history,
        )
        eval_context = "\n".join(
            [
                f"record_id: {result.record_id}",
                f"turn_index: {result.turn_index}",
                f"question: {result.question}",
                f"gold_answer: {result.gold_answer}",
                f"predicted_answer: {result.predicted_answer}",
                f"predicted_numeric: {result.predicted_numeric}",
                f"is_correct: {result.is_correct}",
                f"operation: {result.operation}",
                f"coarse_error_category: {result.error_category}",
                f"fine_error_category: {result.fine_error_category}",
                f"explanation: {result.explanation}",
            ]
        )
        client = AsyncOpenAI()
        response = await client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": f"Source context:\n{source_context}\n\nEvaluation row:\n{eval_context}",
                },
            ],
            text_format=FaithfulnessJudgment,
        )
        if response.output_parsed is None:
            raise RuntimeError("OpenAI response did not contain a parsed judgment")
        return response.output_parsed

    def summarize(self, judgments: list[FaithfulnessJudgment]) -> dict[str, object]:
        """Summarize faithfulness judgments."""
        verdicts = Counter(judgment.verdict for judgment in judgments)
        total = len(judgments)
        return {
            "total": total,
            "verdicts": dict(verdicts.most_common()),
            "average_evidence_grounding_score": self._average(
                [judgment.evidence_grounding_score for judgment in judgments]
            ),
            "average_arithmetic_explanation_score": self._average(
                [judgment.arithmetic_explanation_score for judgment in judgments]
            ),
            "average_prior_turn_usage_score": self._average(
                [judgment.prior_turn_usage_score for judgment in judgments]
            ),
        }

    def _select_rows(
        self, results: list[EvaluationResult], limit: int
    ) -> list[EvaluationResult]:
        failures = [result for result in results if not result.is_correct]
        correct = [result for result in results if result.is_correct]
        failure_limit = min(len(failures), max(1, round(limit * 0.7)))
        selected = failures[:failure_limit]
        selected.extend(correct[: max(0, limit - len(selected))])
        return selected[:limit]

    def _gold_history(self, record_id: str, turn_index: int) -> list[DialogueTurn]:
        record = self.dataset.get(record_id).record
        history: list[DialogueTurn] = []
        for idx in range(turn_index - 1):
            history.append(
                DialogueTurn(
                    question=record.dialogue.conv_questions[idx],
                    answer=(
                        f"{record.dialogue.conv_answers[idx]} "
                        f"(raw numeric: {record.dialogue.executed_answers[idx]})"
                    ),
                )
            )
        return history

    def _average(self, values: list[int]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0
