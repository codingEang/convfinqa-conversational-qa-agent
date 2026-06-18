"""Command line app for ConvFinQA."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from src.data import DEFAULT_DATASET_PATH, ConvFinQADataset
from src.evaluation import Evaluator, summarize_results
from src.judge import LLMJudge
from src.llm import ConvFinQAAgent, backend_from_name, pretty_json
from src.models import DialogueTurn, EvaluationResult, FaithfulnessJudgment
from src.regression import RegressionEvaluator
from src.result_analysis import ResultAnalyzer

app = typer.Typer(
    name="main",
    help="ConvFinQA conversational financial QA prototype",
    add_completion=True,
    no_args_is_help=True,
)
console = Console()


def load_dataset(dataset_path: Path) -> ConvFinQADataset:
    """Load the dataset and render CLI-friendly errors."""
    try:
        return ConvFinQADataset.load(dataset_path)
    except Exception as exc:
        raise typer.BadParameter(str(exc)) from exc


def build_agent(
    backend: str,
    model: str,
    max_repair_attempts: int = 1,
    use_llm_critic: bool = False,
) -> ConvFinQAAgent:
    """Create the configured agent."""
    return ConvFinQAAgent(
        backend=backend_from_name(backend, model=model),
        max_repair_attempts=max_repair_attempts,
        use_llm_critic=use_llm_critic,
    )


@app.command()
def profile(
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Print dataset statistics."""
    dataset = load_dataset(dataset_path)
    console.print_json(pretty_json(dataset.profile()))


@app.command()
def show_record(
    record_id: str = typer.Argument(..., help="ID of the record to inspect"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Show a compact view of one record."""
    dataset = load_dataset(dataset_path)
    split_record = dataset.get(record_id)
    record = split_record.record
    console.print(f"[bold]Record:[/bold] {record.id} ([cyan]{split_record.split}[/cyan])")
    console.print(f"[bold]Turns:[/bold] {record.features.num_dialogue_turns}")
    console.print(f"[bold]Type 2 conversation:[/bold] {record.features.has_type2_question}")
    console.print("\n[bold]Table[/bold]")
    table = Table(show_lines=True)
    table.add_column("Row")
    columns = sorted({column for row in record.doc.table.values() for column in row})
    for column in columns:
        table.add_column(column)
    for row_name, values in record.doc.table.items():
        table.add_row(row_name, *[str(values.get(column, "")) for column in columns])
    console.print(table)
    console.print("\n[bold]Dialogue[/bold]")
    for idx, question in enumerate(record.dialogue.conv_questions, start=1):
        answer = record.dialogue.conv_answers[idx - 1]
        console.print(f"{idx}. [blue]{question}[/blue] -> [green]{answer}[/green]")


@app.command()
def chat(
    record_id: str = typer.Argument(..., help="ID of the record to chat about"),
    backend: str = typer.Option("openai", help="Backend: openai or heuristic"),
    model: str = typer.Option("gpt-5.4-mini", help="OpenAI model for the openai backend"),
    max_repair_attempts: int = typer.Option(1, help="Max plan-repair attempts"),
    use_llm_critic: bool = typer.Option(False, help="Run optional LLM plan critic"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Chat with the agent about a specific record."""
    dataset = load_dataset(dataset_path)
    record = dataset.get(record_id).record
    agent = build_agent(
        backend=backend,
        model=model,
        max_repair_attempts=max_repair_attempts,
        use_llm_critic=use_llm_critic,
    )
    history: list[DialogueTurn] = []
    console.print("[dim]Type 'exit' or 'quit' to stop.[/dim]")
    while True:
        message = input(">>> ")
        if message.strip().lower() in {"exit", "quit"}:
            break
        answer = asyncio.run(agent.answer(record=record, question=message, history=history))
        console.print(f"[blue][bold]assistant:[/bold] {answer.answer}[/blue]")
        console.print(f"[dim]{answer.explanation}[/dim]")
        history.append(DialogueTurn(question=message, answer=agent.history_answer(answer)))


@app.command()
def answer_gold_turn(
    record_id: str = typer.Argument(..., help="ID of the record to answer"),
    turn: int = typer.Argument(..., help="1-based gold dialogue turn to answer"),
    backend: str = typer.Option("openai", help="Backend: openai or heuristic"),
    model: str = typer.Option("gpt-5.4-mini", help="OpenAI model for the openai backend"),
    max_repair_attempts: int = typer.Option(1, help="Max plan-repair attempts"),
    use_llm_critic: bool = typer.Option(False, help="Run optional LLM plan critic"),
    use_gold_history: bool = typer.Option(
        True, help="Use previous gold answers as dialogue history"
    ),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Answer one labelled turn from the dataset."""
    dataset = load_dataset(dataset_path)
    record = dataset.get(record_id).record
    if turn < 1 or turn > record.features.num_dialogue_turns:
        raise typer.BadParameter(f"Turn must be between 1 and {record.features.num_dialogue_turns}")

    history: list[DialogueTurn] = []
    for idx in range(turn - 1):
        history.append(
            DialogueTurn(
                question=record.dialogue.conv_questions[idx],
                answer=record.dialogue.conv_answers[idx] if use_gold_history else "",
            )
        )
    question = record.dialogue.conv_questions[turn - 1]
    agent = build_agent(
        backend=backend,
        model=model,
        max_repair_attempts=max_repair_attempts,
        use_llm_critic=use_llm_critic,
    )
    response = asyncio.run(agent.answer(record=record, question=question, history=history))
    console.print(f"[bold]Question:[/bold] {question}")
    console.print(f"[bold]Prediction:[/bold] {response.answer}")
    console.print(f"[bold]Gold:[/bold] {record.dialogue.executed_answers[turn - 1]}")
    console.print_json(response.model_dump_json(indent=2))


@app.command()
def evaluate(
    split: str = typer.Option("dev", help="Dataset split to evaluate"),
    limit: int | None = typer.Option(20, help="Max records to evaluate"),
    concurrency: int = typer.Option(3, help="Concurrent records for API-backed eval"),
    backend: str = typer.Option("openai", help="Backend: openai or heuristic"),
    model: str = typer.Option("gpt-5.4-mini", help="OpenAI model for the openai backend"),
    max_repair_attempts: int = typer.Option(1, help="Max plan-repair attempts"),
    use_llm_critic: bool = typer.Option(False, help="Run optional LLM plan critic"),
    use_gold_history: bool = typer.Option(
        False, help="Use previous gold answers instead of predicted answers"
    ),
    turn_timeout_seconds: float = typer.Option(
        45.0, help="Timeout in seconds for each model turn"
    ),
    show_progress: bool = typer.Option(True, help="Print per-record progress"),
    output_path: Path | None = typer.Option(None, help="Optional JSONL output file"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Evaluate the agent over a split."""
    dataset = load_dataset(dataset_path)
    agent = build_agent(
        backend=backend,
        model=model,
        max_repair_attempts=max_repair_attempts,
        use_llm_critic=use_llm_critic,
    )
    evaluator = Evaluator(agent=agent, turn_timeout_seconds=turn_timeout_seconds)
    started_at = time.perf_counter()
    rolling_results: list[EvaluationResult] = []

    def progress(
        completed: int,
        total: int,
        record: object,
        record_results: list[EvaluationResult],
    ) -> None:
        if not show_progress:
            return
        rolling_results.extend(record_results)
        correct = sum(result.is_correct for result in rolling_results)
        turns = len(rolling_results)
        accuracy = correct / turns if turns else 0.0
        elapsed = time.perf_counter() - started_at
        record_id = getattr(record, "id", "<unknown>")
        console.print(
            "[dim]"
            f"progress {completed}/{total} records | "
            f"{turns} turns | accuracy={accuracy:.4f} | "
            f"elapsed={elapsed:.1f}s | last={record_id}"
            "[/dim]"
        )

    results = asyncio.run(
        evaluator.evaluate_records(
            records=dataset.iter_split(split),
            split=split,
            limit=limit,
            concurrency=concurrency,
            use_gold_history=use_gold_history,
            progress_callback=progress,
        )
    )
    console.print_json(pretty_json(summarize_results(results)))
    if output_path:
        write_results(output_path, results)
        console.print(f"[green]Wrote per-turn results to {output_path}[/green]")


@app.command()
def analyze_results(
    results_path: Path = typer.Argument(..., help="Evaluation JSONL file to analyze"),
    failure_limit: int = typer.Option(10, help="Number of representative failures"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Analyze an evaluation JSONL file."""
    dataset = load_dataset(dataset_path)
    analyzer = ResultAnalyzer(dataset=dataset)
    results = analyzer.load_results(results_path)
    console.print_json(analyzer.to_json(results=results, failure_limit=failure_limit))


@app.command()
def judge_results(
    results_path: Path = typer.Argument(..., help="Evaluation JSONL file to judge"),
    limit: int = typer.Option(20, help="Max rows to judge"),
    model: str = typer.Option("gpt-4o-mini", help="OpenAI model for judging"),
    output_path: Path | None = typer.Option(None, help="Optional judgment JSONL path"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Run LLM-as-judge over explanation faithfulness."""
    dataset = load_dataset(dataset_path)
    analyzer = ResultAnalyzer(dataset=dataset)
    results = analyzer.load_results(results_path)
    judge = LLMJudge(model=model, dataset=dataset)
    judgments = asyncio.run(judge.judge_results(results=results, limit=limit))
    console.print_json(pretty_json(judge.summarize(judgments)))
    if output_path:
        write_judgments(output_path, judgments)
        console.print(f"[green]Wrote judgments to {output_path}[/green]")


@app.command()
def evaluate_regression(
    backend: str = typer.Option("openai", help="Backend: openai or heuristic"),
    model: str = typer.Option("gpt-5.4-mini", help="OpenAI model for the openai backend"),
    max_repair_attempts: int = typer.Option(1, help="Max plan-repair attempts"),
    use_llm_critic: bool = typer.Option(False, help="Run optional LLM plan critic"),
    use_gold_history: bool = typer.Option(True, help="Use previous gold answers"),
    turn_timeout_seconds: float = typer.Option(
        45.0, help="Timeout in seconds for each model turn"
    ),
    output_path: Path | None = typer.Option(None, help="Optional JSONL output file"),
    dataset_path: Path = typer.Option(DEFAULT_DATASET_PATH, help="Path to dataset JSON"),
) -> None:
    """Evaluate a fixed set of high-signal regression cases."""
    dataset = load_dataset(dataset_path)
    records_by_id = {
        record.id: record
        for records in dataset.records_by_split.values()
        for record in records
    }
    agent = build_agent(
        backend=backend,
        model=model,
        max_repair_attempts=max_repair_attempts,
        use_llm_critic=use_llm_critic,
    )
    evaluator = RegressionEvaluator(
        agent=agent, turn_timeout_seconds=turn_timeout_seconds
    )
    results = asyncio.run(
        evaluator.evaluate_cases(
            records_by_id=records_by_id,
            use_gold_history=use_gold_history,
        )
    )
    console.print_json(pretty_json(summarize_results(results)))
    if output_path:
        write_results(output_path, results)
        console.print(f"[green]Wrote regression results to {output_path}[/green]")


def write_results(output_path: Path, results: list[EvaluationResult]) -> None:
    """Write evaluation results as JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        for result in results:
            file.write(result.model_dump_json() + "\n")


def write_judgments(
    output_path: Path, judgments: list[FaithfulnessJudgment]
) -> None:
    """Write judge results as JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as file:
        for judgment in judgments:
            file.write(judgment.model_dump_json() + "\n")


if __name__ == "__main__":
    app()
