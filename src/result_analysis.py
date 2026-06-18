"""Post-evaluation analysis helpers for JSONL evaluation outputs."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data import ConvFinQADataset
from src.evaluation import AnswerScorer
from src.models import EvaluationResult


class ResultAnalyzer:
    """Analyze per-turn evaluation JSONL files."""

    def __init__(self, dataset: ConvFinQADataset) -> None:
        self.dataset = dataset
        self.scorer = AnswerScorer()

    def load_results(self, path: Path) -> list[EvaluationResult]:
        """Load evaluation results from JSONL."""
        results = [
            EvaluationResult.model_validate_json(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        for result in results:
            if result.fine_error_category is None:
                predicted: float | str | None = result.predicted_numeric
                if predicted is None:
                    predicted = result.predicted_answer or None
                result.fine_error_category = self.scorer.categorize_fine(
                    predicted=predicted,
                    gold=result.gold_answer,
                    explanation=result.explanation,
                    question=result.question,
                    operation=result.operation,
                )
        return results

    def summarize(self, results: list[EvaluationResult]) -> dict[str, object]:
        """Return detailed accuracy slices for reporting."""
        records_by_id = {
            record.id: record
            for records in self.dataset.records_by_split.values()
            for record in records
        }
        return {
            "overall": self._accuracy_block(results),
            "by_turn": {
                str(turn): self._accuracy_block(items)
                for turn, items in self._group_by_turn(results).items()
            },
            "by_conversation_type": {
                "type1": self._accuracy_block(
                    [
                        result
                        for result in results
                        if not records_by_id[result.record_id].features.has_type2_question
                    ]
                ),
                "type2": self._accuracy_block(
                    [
                        result
                        for result in results
                        if records_by_id[result.record_id].features.has_type2_question
                    ]
                ),
            },
            "by_question_pattern": {
                "percentage": self._accuracy_block(
                    self._filter_questions(results, r"percent|percentage|%")
                ),
                "difference_change": self._accuracy_block(
                    self._filter_questions(
                        results, r"difference|change|fluctuation|increase|decrease"
                    )
                ),
                "followup": self._accuracy_block(
                    self._filter_questions(
                        results, r"\b(and|what about|this|that|then|so|it)\b"
                    )
                ),
            },
            "error_categories": dict(
                Counter(result.error_category for result in results).most_common()
            ),
            "fine_error_categories": dict(
                Counter(
                    result.fine_error_category or result.error_category
                    for result in results
                ).most_common()
            ),
            "trace_totals": self._trace_totals(results),
        }

    def sample_failures(
        self, results: list[EvaluationResult], limit: int = 10
    ) -> list[dict[str, object]]:
        """Return representative failure records for human inspection."""
        failures = [result for result in results if not result.is_correct]
        selected: list[EvaluationResult] = []
        seen_records: set[str] = set()
        for category in [
            "percentage_scale",
            "no_numeric_answer",
            "format_or_text_mismatch",
            "wrong_value_or_operation",
        ]:
            for result in failures:
                if result.error_category == category and result.record_id not in seen_records:
                    selected.append(result)
                    seen_records.add(result.record_id)
                    break
        for result in failures:
            if len(selected) >= limit:
                break
            if result.turn_index >= 5 and result.record_id not in seen_records:
                selected.append(result)
                seen_records.add(result.record_id)
        for result in failures:
            if len(selected) >= limit:
                break
            if result.record_id not in seen_records:
                selected.append(result)
                seen_records.add(result.record_id)

        return [
            {
                "record_id": result.record_id,
                "turn_index": result.turn_index,
                "question": result.question,
                "gold_answer": result.gold_answer,
                "predicted_answer": result.predicted_answer,
                "predicted_numeric": result.predicted_numeric,
                "error_category": result.error_category,
                "fine_error_category": result.fine_error_category,
                "operation": result.operation,
                "review_notes": result.review_notes,
                "critic_notes": result.critic_notes,
                "repair_notes": result.repair_notes,
                "latency_ms": result.latency_ms,
                "trace": result.trace.model_dump() if result.trace else None,
                "explanation": result.explanation,
            }
            for result in selected[:limit]
        ]

    def to_json(self, results: list[EvaluationResult], failure_limit: int = 10) -> str:
        """Serialize detailed analysis as pretty JSON."""
        payload = {
            "summary": self.summarize(results),
            "sample_failures": self.sample_failures(results, limit=failure_limit),
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    def _accuracy_block(self, results: list[EvaluationResult]) -> dict[str, float | int]:
        total = len(results)
        correct = sum(result.is_correct for result in results)
        return {
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else 0.0,
        }

    def _group_by_turn(
        self, results: list[EvaluationResult]
    ) -> dict[int, list[EvaluationResult]]:
        grouped: defaultdict[int, list[EvaluationResult]] = defaultdict(list)
        for result in results:
            grouped[result.turn_index].append(result)
        return dict(sorted(grouped.items()))

    def _filter_questions(
        self, results: list[EvaluationResult], pattern: str
    ) -> list[EvaluationResult]:
        return [result for result in results if re.search(pattern, result.question.lower())]

    def _trace_totals(self, results: list[EvaluationResult]) -> dict[str, int]:
        totals: Counter[str] = Counter()
        for result in results:
            if not result.trace:
                continue
            totals["plan_calls"] += result.trace.plan_calls
            totals["repair_calls"] += result.trace.repair_calls
            totals["critic_calls"] += result.trace.critic_calls
            totals["judge_calls"] += result.trace.judge_calls
            totals["input_tokens"] += result.trace.input_tokens
            totals["output_tokens"] += result.trace.output_tokens
            totals["total_tokens"] += result.trace.total_tokens
        return dict(totals)
