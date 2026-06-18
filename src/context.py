"""Prompt/context construction for conversational financial QA."""

from __future__ import annotations

from src.models import ConvFinQARecord, DialogueTurn


class ContextPacker:
    """Build compact source context for a single ConvFinQA record."""

    def __init__(self, max_text_chars: int = 12_000) -> None:
        self.max_text_chars = max_text_chars

    def pack(
        self,
        record: ConvFinQARecord,
        question: str,
        history: list[DialogueTurn],
    ) -> str:
        """Serialize document, table, history, and current question."""
        return "\n\n".join(
            [
                f"Record id: {record.id}",
                self._pack_document(record),
                self._pack_history(history),
                f"Current user question:\n{question}",
            ]
        )

    def _pack_document(self, record: ConvFinQARecord) -> str:
        text = "\n".join(
            [
                "Document pre-text:",
                self._clip(record.doc.pre_text),
                "",
                "Financial table:",
                self._pack_table(record),
                "",
                "Document post-text:",
                self._clip(record.doc.post_text),
            ]
        )
        return text

    def _pack_table(self, record: ConvFinQARecord) -> str:
        lines: list[str] = []
        for row_name, values in record.doc.table.items():
            cells = [f"{column}: {value}" for column, value in values.items()]
            lines.append(f"- {row_name} | " + " | ".join(cells))
        return "\n".join(lines)

    def _pack_history(self, history: list[DialogueTurn]) -> str:
        if not history:
            return "Previous dialogue turns: none"
        lines = ["Previous dialogue turns:"]
        for idx, turn in enumerate(history, start=1):
            lines.append(f"{idx}. User: {turn.question}")
            lines.append(f"   Assistant: {turn.answer}")
        return "\n".join(lines)

    def _clip(self, text: str) -> str:
        if len(text) <= self.max_text_chars:
            return text
        return text[: self.max_text_chars] + "\n...[truncated]"
