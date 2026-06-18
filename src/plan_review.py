"""Deterministic review of LLM calculation plans.

This layer is intentionally small. It is not a replacement for the model; it
guards against high-frequency, high-impact operation mistakes found during
evaluation.
"""

from __future__ import annotations

import re
from copy import deepcopy

from src.models import EvidenceValue, Operation, ReasoningPlan


class PlanReviewer:
    """Review and conservatively correct structured reasoning plans."""

    _RATIO_PATTERNS = (
        r"\brepresent(?:s|ed)?\b.*\bin relation to\b",
        r"\bas a percentage of\b",
        r"\bwhat percentage of\b",
        r"\bwhat portion of\b",
        r"\bdivided by\b",
    )
    _YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")

    def review(self, question: str, plan: ReasoningPlan) -> tuple[ReasoningPlan, list[str]]:
        """Return a reviewed plan plus human-readable review notes."""
        reviewed = deepcopy(plan)
        notes: list[str] = []
        text = f"{question} {plan.resolved_question}".lower()

        if self._looks_like_ratio_question(text) and reviewed.calculation.operation == Operation.PERCENT_CHANGE:
            reviewed.calculation.operation = Operation.RATIO
            reviewed.calculation.rationale = (
                reviewed.calculation.rationale
                + " | PlanReviewer: changed percent_change to ratio because the question asks how one value represents another."
            )
            notes.append("Corrected operation from percent_change to ratio for represent/portion wording.")

        if self._asks_for_percentage_display(text) and reviewed.calculation.operation in {
            Operation.RATIO,
            Operation.DIVIDE,
        }:
            if not reviewed.calculation.display_as_percentage:
                reviewed.calculation.display_as_percentage = True
                notes.append("Enabled percentage display for a ratio/division percentage question.")

        self._review_two_period_direction(text, reviewed, notes)

        if reviewed.calculation.operation == Operation.DIVIDE and len(reviewed.calculation.operands) != 2:
            notes.append("Flagged invalid divide plan: divide requires exactly two operands.")
        if reviewed.calculation.operation == Operation.SUBTRACT and len(reviewed.calculation.operands) != 2:
            notes.append("Flagged invalid subtract plan: subtract requires exactly two operands.")

        return reviewed, notes

    def _looks_like_ratio_question(self, text: str) -> bool:
        return any(re.search(pattern, text) for pattern in self._RATIO_PATTERNS)

    def _asks_for_percentage_display(self, text: str) -> bool:
        return bool(re.search(r"\bpercent(?:age)?\b|%", text))

    def _review_two_period_direction(
        self, text: str, plan: ReasoningPlan, notes: list[str]
    ) -> None:
        """Reorder two-period subtraction/change operands when evidence identifies years."""
        if plan.calculation.operation not in {Operation.SUBTRACT, Operation.PERCENT_CHANGE}:
            return
        if len(plan.calculation.operands) != 2:
            return

        year_order = self._extract_year_order(text)
        if len(year_order) < 2:
            return

        desired_years = self._desired_operand_years(
            text=text,
            year_order=year_order,
            operation=plan.calculation.operation,
        )
        if desired_years is None:
            return

        operand_years = [
            self._infer_operand_year(operand, plan.evidence)
            for operand in plan.calculation.operands
        ]
        if any(year is None for year in operand_years):
            return

        matched_years = [year for year in operand_years if year is not None]
        if matched_years == desired_years:
            return
        if sorted(matched_years) != sorted(desired_years):
            return

        reordered_operands = [
            plan.calculation.operands[matched_years.index(year)] for year in desired_years
        ]
        plan.calculation.operands = reordered_operands
        plan.calculation.rationale = (
            plan.calculation.rationale
            + " | PlanReviewer: reordered two-period operands to match the question direction."
        )
        notes.append(
            "Reordered two-period operands using years found in the question and evidence."
        )

    def _extract_year_order(self, text: str) -> list[str]:
        years: list[str] = []
        for match in self._YEAR_PATTERN.finditer(text):
            year = match.group(0)
            if year not in years:
                years.append(year)
        return years[:2]

    def _desired_operand_years(
        self, text: str, year_order: list[str], operation: Operation
    ) -> list[str] | None:
        first_year, second_year = year_order[0], year_order[1]
        has_directional_word = re.search(
            r"\b(increase|increased|decrease|decreased|decline|declined)\b", text
        )
        has_explicit_from_to_change = re.search(
            rf"\b(change|changed)\b.*\bfrom\s+{first_year}\s+to\s+{second_year}\b",
            text,
        ) or re.search(
            rf"\bfrom\s+{first_year}\s+to\s+{second_year}\b.*\b(change|changed)\b",
            text,
        )
        if not has_directional_word and not has_explicit_from_to_change:
            return None

        asks_positive_decrease = re.search(r"\b(decrease|decreased|decline|declined)\b", text)
        if asks_positive_decrease and operation == Operation.SUBTRACT:
            return [first_year, second_year]
        if asks_positive_decrease and operation == Operation.PERCENT_CHANGE:
            return None
        return [second_year, first_year]

    def _infer_operand_year(
        self, operand: float, evidence: list[EvidenceValue]
    ) -> str | None:
        for value in evidence:
            numeric_value = self._to_float(value.value)
            if numeric_value is None:
                continue
            if abs(numeric_value - operand) > max(1e-9, abs(operand) * 1e-9):
                continue
            evidence_text = f"{value.label} {value.source}"
            match = self._YEAR_PATTERN.search(evidence_text)
            if match:
                return match.group(0)
        return None

    def _to_float(self, value: float | str) -> float | None:
        if isinstance(value, float | int):
            return float(value)
        cleaned = value.replace(",", "").replace("$", "").replace("%", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
