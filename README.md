# ConvFinQA Conversational Financial QA Agent

This repository contains an LLM prototype for answering conversational numerical reasoning questions over semi-structured financial documents with text and tables.

## Method

The prototype uses a conversation-aware agent:

1. Load and validate ConvFinQA records with Pydantic.
2. Pack the financial document, table, current question, and previous turns into model context.
3. Ask an OpenAI Responses API model for a structured `ReasoningPlan`.
4. Review the plan with a deterministic `PlanReviewer` guardrail.
5. Repair invalid plans once when the deterministic calculator rejects them.
6. Execute the typed `CalculationPlan` with a deterministic calculator.
7. Return the answer plus evidence and explanation.
8. Evaluate sequentially over labelled dialogue turns and analyze JSONL outputs.

```mermaid
flowchart LR
  A["ConvFinQA record"] --> B["Pydantic loader"]
  B --> C["Context packer"]
  C --> D["LLM structured reasoning plan"]
  D --> E["PlanReviewer guardrail"]
  E --> F["Deterministic calculator"]
  F --> G["Answer + explanation"]
  G --> H["Evaluator + error analysis"]
```

## Why This Design

ConvFinQA is mainly a conversational state and numerical reasoning problem. The local dataset has `3458` conversations and `12594` questions. Many questions contain follow-up language such as "what about", "and", "this", or "that", so prior turns must be passed into the model. Most labelled calculations involve subtraction, division, addition, and multiplication, so deterministic tool execution is safer than asking the model to do arithmetic in free text.

The design demonstrates applied AI engineering patterns that are useful in production:

- Structured outputs via Pydantic models.
- Async evaluation over multiple records.
- Deterministic tool execution for arithmetic.
- Lightweight deterministic plan review for high-frequency operation, scale, and explicit two-year direction mistakes.
- One-step repair loop for invalid structured plans.
- Clear error categories for iteration.
- Reproducible JSONL result analysis.
- Configurable model/backend.
- Tests, linting, type checking, and modular code.

## Setup

```bash
uv sync
```

## Dataset

The full cleaned ConvFinQA dataset is treated as a local input and is not committed to this repository. Place it at:

```text
data/convfinqa_dataset.json
```

The CLI and tests use that path by default. If your dataset lives elsewhere, pass `--dataset-path`.

For the OpenAI backend:

```bash
export OPENAI_API_KEY="..."
```

The default model is `gpt-5.4-mini`, chosen after comparing models on the dev split. Override it from the CLI if needed.

## Commands

Show dataset profile:

```bash
uv run main profile
```

Inspect one record:

```bash
uv run main show-record Single_JKHY/2009/page_28.pdf-3
```

Answer one labelled dataset turn with previous gold history:

```bash
uv run main answer-gold-turn Single_JKHY/2009/page_28.pdf-3 4 --backend openai
```

Interactive chat over a record:

```bash
uv run main chat Single_JKHY/2009/page_28.pdf-3 --backend openai
```

Run an API-backed evaluation:

```bash
uv run main evaluate --split dev --limit 50 --backend openai --output-path outputs/dev_eval.jsonl
```

The evaluation command prints per-record progress by default. Use `--no-show-progress` for cleaner scripted output.

Run the fixed regression set:

```bash
uv run main evaluate-regression --backend openai --output-path outputs/regression_eval.jsonl
```

Run a planner/critic experiment on a small slice:

```bash
uv run main evaluate --split dev --limit 50 --backend openai --use-llm-critic --output-path outputs/dev_critic_eval.jsonl
```

Analyze an evaluation file:

```bash
uv run main analyze-results outputs/dev_eval.jsonl --failure-limit 10
```

Judge explanation faithfulness on sampled rows:

```bash
uv run main judge-results outputs/dev_eval.jsonl --limit 20 --output-path outputs/judgments.jsonl
```

Run the local heuristic smoke-test backend without an API key:

```bash
uv run main evaluate --split dev --limit 5 --backend heuristic
```

## Validation

```bash
uv run python -m unittest discover -s tests
uv run ruff check .
uv run mypy src
```

Current local validation:

- Unit tests: 14 passed.
- Ruff: passed.
- Mypy: passed.

API-backed evaluation already run during development:

| Model | Scope | Turns | Accuracy | Notes |
| --- | ---: | ---: | ---: | --- |
| `gpt-5.4-mini` | first 50 dev records | 185 | 0.7838 | Best 50-record default run |
| `gpt-5-mini` | first 50 dev records | 185 | 0.7135 | Rerun confirmed slower runtime than selected default |
| `gpt-5.4-mini` | full dev | 1490 | 0.7604 | Fresh full-dev current-pipeline run |
| `gpt-4o-mini` | full dev | 1490 | 0.7074 | Fresh full-dev current-pipeline baseline |
| `gpt-5.4-mini` + LLM critic | first 50 dev records | 185 | 0.7459 | More calls and lower accuracy than the default first-50 run |
| `gpt-5-mini` + LLM critic | first 50 dev records | 185 | 0.7189 | Tiny gain over its default run, but very slow |

## Project Structure

- `src/models.py`: Pydantic models for data and structured outputs.
- `src/data.py`: dataset loader and profile helper.
- `src/context.py`: document/table/history context packing.
- `src/llm.py`: OpenAI and heuristic reasoning backends.
- `src/plan_review.py`: deterministic guardrail over LLM calculation plans.
- `src/calculator.py`: deterministic financial arithmetic.
- `src/evaluation.py`: sequential evaluation and error summaries.
- `src/result_analysis.py`: post-evaluation slicing and representative failure sampling.
- `src/regression.py`: fixed high-signal regression cases.
- `src/judge.py`: LLM-as-judge explanation faithfulness evaluation.
- `src/main.py`: Typer CLI.
- `tests/test_core.py`: unit tests.

## AI Assistance

I used AI assistance as a development aid while building this prototype. The main areas were brainstorming design alternatives, checking implementation details, drafting some code/report text, and reviewing evaluation failures. I made the final method choices, selected the default model based on measured results, reviewed the generated suggestions, and validated the implementation with tests, linting, type checking, CLI smoke tests, and API-backed evaluations.
