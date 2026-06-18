"""Unit tests for the ConvFinQA implementation."""

from __future__ import annotations

import asyncio
import unittest

from src.calculator import FinancialCalculator
from src.context import ContextPacker
from src.data import ConvFinQADataset
from src.evaluation import AnswerScorer
from src.llm import ConvFinQAAgent, ReasoningBackend
from src.models import (
    CalculationPlan,
    ConvFinQARecord,
    DialogueTurn,
    EvaluationResult,
    EvidenceValue,
    Operation,
    ReasoningPlan,
)
from src.plan_review import PlanReviewer
from src.result_analysis import ResultAnalyzer


class DatasetTests(unittest.TestCase):
    """Dataset loading tests."""

    def test_loads_cleaned_dataset(self) -> None:
        """Load all records and verify the expected split counts."""
        dataset = ConvFinQADataset.load()
        profile = dataset.profile()
        self.assertEqual(profile["splits"], {"train": 3037, "dev": 421})
        self.assertEqual(profile["records"], 3458)
        self.assertEqual(profile["questions"], 12594)


class CalculatorTests(unittest.TestCase):
    """Calculator behavior tests."""

    def test_percent_change(self) -> None:
        """Compute percent change as a ratio for financial questions."""
        calculator = FinancialCalculator()
        result = calculator.compute(
            CalculationPlan(
                operation=Operation.PERCENT_CHANGE,
                operands=[206588, 181001],
                rationale="Change from 2008 to 2009.",
            )
        )
        self.assertAlmostEqual(result or 0, 0.14136, places=4)

    def test_percentage_formatting(self) -> None:
        """Format ratio answers as percentages for display."""
        calculator = FinancialCalculator()
        self.assertEqual(calculator.format_answer(0.14136, True), "14.136%")


class ContextTests(unittest.TestCase):
    """Context packing tests."""

    def test_includes_previous_turns(self) -> None:
        """Pack prior turns so follow-up questions can be resolved."""
        dataset = ConvFinQADataset.load()
        record = dataset.get("Single_JKHY/2009/page_28.pdf-3").record
        context = ContextPacker().pack(
            record=record,
            question="what percentage change does this represent?",
            history=[
                DialogueTurn(
                    question="what is the net cash from operating activities in 2009?",
                    answer="206588",
                )
            ],
        )
        self.assertIn("Previous dialogue turns", context)
        self.assertIn("206588", context)
        self.assertIn("Financial table", context)


class ScorerTests(unittest.TestCase):
    """Answer scoring tests."""

    def test_float_tolerance(self) -> None:
        """Allow small floating-point differences."""
        scorer = AnswerScorer()
        self.assertTrue(scorer.is_correct(0.1413601, 0.14136))

    def test_percentage_string_parsing(self) -> None:
        """Parse percentage strings into ratio-style gold answers."""
        scorer = AnswerScorer()
        self.assertTrue(scorer.is_correct("14.136%", 0.14136))

    def test_fine_error_labels_direction_error(self) -> None:
        """Classify sign-flipped numeric predictions as direction errors."""
        scorer = AnswerScorer()
        category = scorer.categorize_fine(
            predicted=-2636,
            gold=2636,
            explanation="",
            question="what was the increase from 2013 to 2014?",
            operation="subtract",
        )
        self.assertEqual(category, "direction_sign_error")


class PlanReviewerTests(unittest.TestCase):
    """Plan-review guardrail tests."""

    def test_corrects_ratio_question_mislabelled_as_percent_change(self) -> None:
        """Change percent_change to ratio for represent-in-relation wording."""
        plan = ReasoningPlan(
            resolved_question="How much does the change represent in relation to the base?",
            answer_kind="calculation",
            calculation=CalculationPlan(
                operation=Operation.PERCENT_CHANGE,
                operands=[35.8, 25.14],
                display_as_percentage=True,
                rationale="Initial model plan.",
            ),
            confidence=0.8,
            notes="",
        )
        reviewed, notes = PlanReviewer().review(
            question="how much does that change represent in relation to this base?",
            plan=plan,
        )
        self.assertEqual(reviewed.calculation.operation, Operation.RATIO)
        self.assertTrue(notes)

    def test_reorders_subtraction_for_increase_between_years(self) -> None:
        """Use evidence years to make increase questions compute later minus earlier."""
        plan = ReasoningPlan(
            resolved_question="What was the increase from 2013 to 2014?",
            answer_kind="calculation",
            evidence=[
                EvidenceValue(label="value in 2013", value=100.0, source="table 2013"),
                EvidenceValue(label="value in 2014", value=125.0, source="table 2014"),
            ],
            calculation=CalculationPlan(
                operation=Operation.SUBTRACT,
                operands=[100.0, 125.0],
                rationale="Initial model plan.",
            ),
            confidence=0.8,
            notes="",
        )
        reviewed, notes = PlanReviewer().review(
            question="what was the increase from 2013 to 2014?",
            plan=plan,
        )
        self.assertEqual(reviewed.calculation.operands, [125.0, 100.0])
        self.assertTrue(any("Reordered two-period operands" in note for note in notes))

    def test_reorders_subtraction_for_positive_decrease(self) -> None:
        """Use evidence years to make decrease questions compute earlier minus later."""
        plan = ReasoningPlan(
            resolved_question="What was the decrease from 2013 to 2014?",
            answer_kind="calculation",
            evidence=[
                EvidenceValue(label="value in 2013", value=125.0, source="table 2013"),
                EvidenceValue(label="value in 2014", value=100.0, source="table 2014"),
            ],
            calculation=CalculationPlan(
                operation=Operation.SUBTRACT,
                operands=[100.0, 125.0],
                rationale="Initial model plan.",
            ),
            confidence=0.8,
            notes="",
        )
        reviewed, notes = PlanReviewer().review(
            question="what was the decrease from 2013 to 2014?",
            plan=plan,
        )
        self.assertEqual(reviewed.calculation.operands, [125.0, 100.0])
        self.assertTrue(any("Reordered two-period operands" in note for note in notes))

    def test_does_not_reorder_without_year_evidence(self) -> None:
        """Avoid direction rewrites when operands cannot be grounded to years."""
        plan = ReasoningPlan(
            resolved_question="What was the increase from 2013 to 2014?",
            answer_kind="calculation",
            evidence=[],
            calculation=CalculationPlan(
                operation=Operation.SUBTRACT,
                operands=[100.0, 125.0],
                rationale="Initial model plan.",
            ),
            confidence=0.8,
            notes="",
        )
        reviewed, notes = PlanReviewer().review(
            question="what was the increase from 2013 to 2014?",
            plan=plan,
        )
        self.assertEqual(reviewed.calculation.operands, [100.0, 125.0])
        self.assertFalse(any("Reordered two-period operands" in note for note in notes))

    def test_does_not_reorder_ambiguous_difference_between_years(self) -> None:
        """Avoid changing generic difference-between plans without direction wording."""
        plan = ReasoningPlan(
            resolved_question="What was the difference between 2008 and 2007?",
            answer_kind="calculation",
            evidence=[
                EvidenceValue(label="value in 2008", value=93.0, source="table 2008"),
                EvidenceValue(label="value in 2007", value=103.0, source="table 2007"),
            ],
            calculation=CalculationPlan(
                operation=Operation.SUBTRACT,
                operands=[93.0, 103.0],
                rationale="Initial model plan.",
            ),
            confidence=0.8,
            notes="",
        )
        reviewed, notes = PlanReviewer().review(
            question="what was the difference between the two years?",
            plan=plan,
        )
        self.assertEqual(reviewed.calculation.operands, [93.0, 103.0])
        self.assertFalse(any("Reordered two-period operands" in note for note in notes))


class RepairLoopTests(unittest.TestCase):
    """Agent repair-loop tests."""

    def test_repairs_calculator_rejected_plan(self) -> None:
        """Repair an invalid divide plan once."""
        dataset = ConvFinQADataset.load()
        record = dataset.get("Single_JKHY/2009/page_28.pdf-3").record
        agent = ConvFinQAAgent(backend=RepairBackend(), max_repair_attempts=1)
        answer = asyncio.run(
            agent.answer(
                record=record,
                question="what is ten divided by two?",
                history=[],
            )
        )
        self.assertEqual(answer.numeric_answer, 5)
        self.assertEqual(len(answer.repair_notes), 1)
        self.assertEqual(answer.trace, None)


class RepairBackend(ReasoningBackend):
    """Backend that emits one invalid plan and then repairs it."""

    async def make_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> ReasoningPlan:
        """Return a divide plan with too many operands."""
        del record, question, history
        return ReasoningPlan(
            resolved_question="what is ten divided by two?",
            answer_kind="calculation",
            calculation=CalculationPlan(
                operation=Operation.DIVIDE,
                operands=[10, 2, 1],
                rationale="Invalid test plan.",
            ),
            confidence=0.8,
            notes="",
        )

    async def repair_plan(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
        failed_plan: ReasoningPlan,
        error_message: str,
    ) -> ReasoningPlan | None:
        """Return a valid divide plan."""
        del record, question, history, failed_plan, error_message
        return ReasoningPlan(
            resolved_question="what is ten divided by two?",
            answer_kind="calculation",
            calculation=CalculationPlan(
                operation=Operation.DIVIDE,
                operands=[10, 2],
                rationale="Repaired test plan.",
            ),
            confidence=0.9,
            notes="",
        )


class ResultAnalyzerTests(unittest.TestCase):
    """Evaluation analysis tests."""

    def test_summarizes_results(self) -> None:
        """Summarize per-turn result slices."""
        dataset = ConvFinQADataset.load()
        analyzer = ResultAnalyzer(dataset=dataset)
        results = [
            EvaluationResult(
                record_id="Single_JKHY/2009/page_28.pdf-3",
                split="train",
                turn_index=1,
                question="what is the net cash from operating activities in 2009?",
                gold_answer=206588.0,
                predicted_answer="206588",
                predicted_numeric=206588.0,
                is_correct=True,
                error_category="correct",
                explanation="",
            ),
            EvaluationResult(
                record_id="Single_JKHY/2009/page_28.pdf-3",
                split="train",
                turn_index=2,
                question="what percentage change does this represent?",
                gold_answer=0.1,
                predicted_answer="0.2",
                predicted_numeric=0.2,
                is_correct=False,
                error_category="wrong_value_or_operation",
                fine_error_category="ratio_or_percentage_semantics",
                explanation="",
            ),
        ]
        summary = analyzer.summarize(results)
        self.assertEqual(summary["overall"]["accuracy"], 0.5)
        self.assertEqual(summary["error_categories"]["wrong_value_or_operation"], 1)
        self.assertEqual(
            summary["fine_error_categories"]["ratio_or_percentage_semantics"], 1
        )


if __name__ == "__main__":
    unittest.main()
