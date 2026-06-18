# ConvFinQA Report

## Executive Summary

This project builds a conversation-aware financial QA agent for the cleaned ConvFinQA dataset. The system answers multi-turn numerical questions over a financial document containing text and a table.

The final prototype combines:

- OpenAI Responses API with Pydantic structured outputs.
- Explicit conversation state.
- Deterministic financial calculation.
- A lightweight deterministic `PlanReviewer` guardrail.
- A one-step repair loop for invalid structured plans.
- Async evaluation with per-turn timeout.
- Reproducible JSONL result analysis.
- CLI commands for profiling, chatting, evaluating, and analyzing failures.

Current measured result:

| Model | Scope | Turns | Accuracy | Runtime | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `gpt-5.4-mini` | first 50 dev records | 185 | 0.7838 | 2m 56s | Best 50-record default run |
| `gpt-5.4-mini` | full dev | 1490 | 0.7604 | 24m 19s | Fresh full-dev run with current pipeline |
| `gpt-4o-mini` | full dev | 1490 | 0.7074 | 35m 02s | Fresh full-dev baseline with current pipeline |

The current default model is `gpt-5.4-mini`.

## Problem Framing

ConvFinQA is not a generic document QA task. It is a **conversational numerical reasoning** task.

The hard parts are:

- Resolving follow-up references such as "what about in 2008?", "and what percentage does this represent?", or "what was it in the previous year?"
- Selecting the right metric, row, and column from a semi-structured financial table.
- Preserving prior turn answers because later turns depend on them.
- Distinguishing similar mathematical intents: difference, ratio, percentage-of, and percent-change.
- Producing answers in the expected numeric scale.

The cleaned local dataset has:

| Metric | Value |
| --- | ---: |
| Train conversations | 3037 |
| Dev conversations | 421 |
| Total conversations | 3458 |
| Total questions | 12594 |
| Type 2 / hybrid conversations | 1010 |
| Duplicate-column records | 77 |
| Non-numeric-value records | 403 |
| Max turns | 9 |

The key design implication is: the system needs reliable stateful reasoning and arithmetic over the provided record.

## Decision Map

```mermaid
flowchart TD
  A["Conversational financial QA"] --> B{"Where is the uncertainty?"}
  B -->|"The record is already provided"| C["Focus on reasoning over the provided context"]
  B -->|"The right source is unknown"| R["Add source lookup layer"]
  C --> D{"Should the model directly produce the final number?"}
  D -->|"Arithmetic reliability risk"| E["Use structured plan + deterministic calculator"]
  D -->|"Simple text answer"| F["Free-text answer baseline"]
  E --> G{"How should model output cross into code?"}
  G -->|"Typed contract"| H["Pydantic structured outputs"]
  G -->|"Loose text"| I["Fragile parsing path"]
  H --> J{"What do eval failures show?"}
  J -->|"Repeated operation mistakes"| K["Add lightweight PlanReviewer"]
  J -->|"Persistent hard failures"| L["Targeted critic experiments"]
```

## Method

The agent has eight stages:

1. `ConvFinQADataset` loads and validates records with Pydantic.
2. `ContextPacker` serializes the document, table, current question, and prior dialogue.
3. `OpenAIReasoningBackend` calls the Responses API and parses a typed `ReasoningPlan`.
4. `PlanReviewer` checks the plan for high-frequency operation mistakes.
5. If the calculator rejects the plan, the backend gets one chance to repair it.
6. `FinancialCalculator` executes the typed `CalculationPlan`.
7. `ConvFinQAAgent` formats the answer, explanation, and history state.
8. `Evaluator` compares predictions with `executed_answers` and writes JSONL results.

```mermaid
flowchart LR
  subgraph Input
    A["record_id"]
    B["current question"]
    C["previous turns"]
  end
  A --> D["Pydantic dataset loader"]
  B --> E["ContextPacker"]
  C --> E
  D --> E
  E --> F["Responses API structured output"]
  F --> G["ReasoningPlan"]
  G --> H["PlanReviewer guardrail"]
  H --> I{"Calculator accepts plan?"}
  I -->|"No"| M["One-step plan repair"]
  M --> H
  I -->|"Yes"| J["FinancialCalculator"]
  J --> K["Answer + explanation"]
  K --> L["Evaluator"]
  L --> N["Accuracy + error analysis"]
```

Runtime sequence:

```mermaid
sequenceDiagram
  participant User
  participant CLI
  participant Agent
  participant LLM
  participant Reviewer
  participant Calculator
  participant Evaluator

  User->>CLI: Ask turn N
  CLI->>Agent: record + question + history
  Agent->>LLM: document/table/history prompt
  LLM-->>Agent: ReasoningPlan
  Agent->>Reviewer: check operation semantics
  Reviewer-->>Agent: reviewed plan + notes
  Agent->>Calculator: CalculationPlan
  alt Calculator rejects plan
    Calculator-->>Agent: structured calculation error
    Agent->>LLM: repair request with failed plan + error
    LLM-->>Agent: repaired ReasoningPlan
    Agent->>Reviewer: review repaired plan
    Agent->>Calculator: repaired CalculationPlan
  end
  Calculator-->>Agent: numeric result
  Agent-->>CLI: answer + evidence + explanation
  CLI->>Evaluator: compare with gold during eval
```

## Context Strategy

Each example is self-contained: the financial text, table, and dialogue history are available for the current record. I therefore focus the context construction on preserving structure rather than searching across a corpus.

The context packer includes:

- Record id.
- Pre-table text.
- Cleaned financial table as row/column text.
- Post-table text.
- Previous user questions and assistant answers.
- Current question.

This is important because later turns often depend on earlier answers. For example, "what percentage does this represent?" is only answerable if "this" can be resolved from prior turns.

## Structured Outputs

Free-form answers are hard to test and debug. This implementation uses a typed boundary between model reasoning and application code.

The model emits a `ReasoningPlan` with:

- `resolved_question`: the standalone version of the follow-up question.
- `answer_kind`: lookup, calculation, text, or unknown.
- `referenced_turns`: prior turns used.
- `evidence`: selected values and short citations.
- `calculation.operation`: add, subtract, divide, ratio, percent_change, etc.
- `calculation.operands`: numbers passed to deterministic tools.
- `display_as_percentage`: formatting choice.
- `confidence` and `notes`.

This makes the model output inspectable and gives the calculator a well-defined input.

## Deterministic Calculation

The model is used for interpretation: resolving context, selecting values, and choosing operations. Python executes the arithmetic.

| Component | Responsibility |
| --- | --- |
| LLM | Resolve context, select values, choose operation |
| Pydantic | Validate model output shape |
| PlanReviewer | Guard against known semantic operation mistakes |
| Calculator | Execute arithmetic exactly |
| Evaluator | Compare with gold numeric answer |

This separation makes the system easier to test and debug. If a prediction is wrong, the evaluation can show whether the failure was value selection, operation choice, numeric scale, or formatting.

## PlanReviewer

The first API evaluation showed a repeated error pattern: the model often confused **ratio** and **percent-change**.

Example:

> "How much does that change represent in relation to this 2005 weighted average exercise price?"

Correct mathematical intent:

```text
ratio(change_amount, base_value)
```

Common model mistake:

```text
percent_change(change_amount, base_value)
```

I added a lightweight deterministic reviewer that targets this specific failure mode. The reviewer currently:

- Changes `percent_change` to `ratio` for "represent in relation to", "as a percentage of", "what percentage of", and "what portion of" wording.
- Enables percentage display for ratio/divide questions that explicitly ask for percentage output.
- Reorders two-period subtraction/change operands only when the question has explicit increase/decrease or "from YEAR to YEAR" wording and the evidence ties each operand to a year.
- Flags invalid operand counts for divide/subtract plans.

This is a focused guardrail built from error analysis. It is cheap, testable, and does not require another model call.

## Repair Loop

The reviewer reduced some wrong-operation failures but also surfaced another issue: some reviewed plans became safer but no longer executable, for example a divide operation with the wrong number of operands. I added a one-step repair loop:

1. The LLM emits a `ReasoningPlan`.
2. `PlanReviewer` applies deterministic checks.
3. `FinancialCalculator` tries to execute the plan.
4. If the calculator raises a structured error, the backend receives:
   - the original context,
   - the failed `ReasoningPlan`,
   - the calculator error message.
5. The model returns one repaired `ReasoningPlan`.
6. The repaired plan is reviewed and executed.

This does not turn every answer into a multi-call workflow. The extra model call only happens when the deterministic calculator rejects the plan. Evaluation JSONL rows include `repair_notes`, `review_notes`, `operation`, `confidence`, and `latency_ms`, so the repair behavior can be inspected after a run.

## Model Selection

I compared models instead of choosing solely by cost.

The table below uses the same current pipeline and the same first 50 dev records for each model. The older first-10 exploratory runs are not used for model selection because they were run before the final evaluation/tracing code path was stabilized.

Fresh 50-record comparison without the optional critic:

| Model | Turns | Accuracy | Runtime | Model calls | Total tokens | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-5.4-mini` | 185 | 0.7838 | 2m 56s | 185 plan | 356,952 | Best default run; selected |
| `gpt-4.1-mini` | 185 | 0.7297 | 4m 10s | 185 plan | 360,284 | Better than `gpt-4o-mini` on this slice |
| `gpt-4o-mini` | 185 | 0.7135 | 4m 32s | 185 plan + 1 repair | 351,817 | Cost-effective baseline |
| `gpt-5-mini` | 185 | 0.7135 | 12m 14s | 183 plan | 497,009 | Rerun confirmed slower runtime; 2 no-answer rows |
| `gpt-5.4-nano` | 185 | 0.6973 | 3m 18s | 185 plan | 362,994 | Fast but weaker reasoning |

Fresh full-dev run:

| Model | Scope | Turns | Accuracy | Runtime | Model calls | Total tokens | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-5.4-mini` | full dev | 1490 | 0.7604 | 24m 19s | 1489 plan + 2 repair | 2,778,623 | Current full-dev result |
| `gpt-4o-mini` | full dev | 1490 | 0.7074 | 35m 02s | 1490 plan + 4 repair | 2,724,314 | Current full-dev baseline |

Decision:

- Use `gpt-4o-mini` for fast, low-cost iteration.
- Use `gpt-5.4-mini` as the default model because this task rewards reasoning quality.
- Keep the LLM critic as an experiment rather than the default path because the measured first-50 results were neutral or worse while using substantially more tokens.

## Evaluation Design

Primary metric:

- **Execution accuracy** against `dialogue.executed_answers`.

Secondary slices:

- Accuracy by turn index.
- Type 1 vs Type 2 conversations.
- Percentage-question accuracy.
- Difference/change-question accuracy.
- Follow-up/reference-heavy-question accuracy.
- Error category distribution.

The evaluator supports two modes:

| Mode | Purpose |
| --- | --- |
| Predicted-history evaluation | Realistic product behavior; later turns receive previous model predictions |
| Gold-history evaluation | Isolates current-turn reasoning by using gold previous answers |

This distinction matters because conversational systems suffer from error propagation. If gold-history accuracy is much higher, the system needs better state recovery. If it is similar, the current-turn reasoning is the bottleneck.

The evaluator also records operational metadata when the backend exposes it:

| Field | Purpose |
| --- | --- |
| `operation` | Shows which deterministic tool the model selected |
| `confidence` | Captures model self-reported uncertainty |
| `review_notes` | Shows deterministic reviewer actions |
| `critic_notes` | Shows optional LLM critic decisions |
| `repair_notes` | Shows calculator-triggered repair attempts |
| `latency_ms` | Measures per-turn latency |
| `trace` | Captures model call counts and token usage |

The `evaluate` command now prints per-record progress by default. During long full-dev runs it reports completed records, evaluated turns, rolling accuracy, elapsed time, and the last completed record id. This can be disabled with `--no-show-progress` when a clean machine-readable console is preferred.

## Full Dev Result

Full dev result with the selected `gpt-5.4-mini` repair-loop pipeline:

| Slice | Turns | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Overall | 1490 | 1133 | 0.7604 |
| Type 1 conversations | 1052 | 815 | 0.7747 |
| Type 2 conversations | 438 | 318 | 0.7260 |
| Percentage questions | 252 | 172 | 0.6825 |
| Difference/change questions | 530 | 396 | 0.7472 |
| Follow-up/reference-heavy questions | 855 | 640 | 0.7485 |

Accuracy by turn:

| Turn | Questions | Accuracy |
| --- | ---: | ---: |
| 1 | 421 | 0.7838 |
| 2 | 421 | 0.7862 |
| 3 | 305 | 0.7410 |
| 4 | 211 | 0.7346 |
| 5 | 108 | 0.6852 |
| 6 | 20 | 0.7500 |
| 7 | 3 | 0.6667 |
| 8 | 1 | 0.0000 |

Error category chart:

```mermaid
pie showData
  title Full dev error categories excluding correct answers
  "wrong_value_or_operation" : 333
  "percentage_scale" : 18
  "no_numeric_answer" : 1
  "format_or_text_mismatch" : 5
```

Finer error taxonomy from the same full-dev JSONL:

| Fine category | Count | What it usually means |
| --- | ---: | --- |
| `direction_or_delta_error` | 94 | The system chose the wrong old/new value or delta semantics |
| `aggregation_error` | 64 | The system summed/multiplied/combined the wrong set of values |
| `source_value_selection_error` | 62 | The system chose the wrong value from the document/table |
| `direction_sign_error` | 48 | The magnitude was right but the sign/direction was wrong |
| `source_value_or_operation_error` | 43 | The failure needs manual review to separate value vs operation |
| `percentage_scale` | 18 | The answer used ratio vs percent display incorrectly |
| `ratio_or_percentage_semantics` | 16 | The ratio/percentage intent was misunderstood |
| `inverse_ratio_error` | 6 | The system computed denominator/numerator instead of numerator/denominator |
| `format_or_text_mismatch` | 5 | The expected answer was textual or specially formatted |
| `no_numeric_answer` | 1 | Timeout or no executable numeric answer |

Finer error taxonomy chart:

```mermaid
xychart-beta
  title "Fine Error Categories Excluding Correct Answers"
  x-axis ["delta", "aggregation", "source", "sign", "value/op", "scale", "ratio", "inverse", "format", "none"]
  y-axis "Count" 0 --> 100
  bar [94, 64, 62, 48, 43, 18, 16, 6, 5, 1]
```

Accuracy by conversation type:

```mermaid
xychart-beta
  title "Accuracy by Conversation Type"
  x-axis ["Type 1", "Type 2"]
  y-axis "Accuracy" 0 --> 1
  bar [0.7747, 0.726]
```

Accuracy by turn:

```mermaid
xychart-beta
  title "Accuracy by Turn Index"
  x-axis ["1", "2", "3", "4", "5", "6", "7", "8"]
  y-axis "Accuracy" 0 --> 1
  bar [0.7838, 0.7862, 0.741, 0.7346, 0.6852, 0.75, 0.6667, 0]
```

## Error Analysis

Error categories on the full dev baseline:

| Category | Count | Interpretation |
| --- | ---: | --- |
| `wrong_value_or_operation` | 333 | Wrong source value, direction, ratio/change semantics, or operation |
| `percentage_scale` | 18 | Ratio vs percent-display mismatch |
| `no_numeric_answer` | 1 | Invalid, incomplete, or timed-out plan |
| `format_or_text_mismatch` | 5 | Text/format mismatch against gold |

The largest category is `wrong_value_or_operation`. This is broad, so I manually inspected representative failures.

Representative failures:

| Failure type | Example | Diagnosis | Likely Fix |
| --- | --- | --- | --- |
| Ratio vs percent-change | "how much does that change represent in relation to this 2005 weighted average exercise price?" gold `1.42403`, predicted `42.402546%` | Model treated ratio(change, base) as percent_change(change, base). | Expand reviewer cases and add examples. |
| Direction error | "what was the increase ... from 2013 to 2014?" gold `2636`, predicted `-2636` | Values likely selected correctly but subtraction order was reversed. | A narrow two-year direction checker was added; remaining cases need better evidence labels or examples. |
| Percentage scale | "what is the change over 100?" gold `0.3781`, predicted `37.81` | Output scale mismatch. | Separate raw ratio and display format more explicitly. |
| Incomplete tool input | "what is the amount ... divided by the total?" | Model emitted divide with wrong number of operands. | Retry when the calculator rejects a plan. |
| Later-turn aggregation | "total amount of those payments in all of the years combined" | Later turns require aggregating prior selected values. | Add state summary and aggregation examples. |

## Planner/Critic Experiment

I implemented an optional LLM critic path behind `--use-llm-critic`. The flow is:

1. Planner emits a structured `ReasoningPlan`.
2. Deterministic `PlanReviewer` applies cheap checks.
3. LLM critic reviews evidence, operation, operands, scale, and prior-turn use.
4. If the critic returns a high-confidence revision, the agent updates the plan.
5. Calculator executes the final plan.

Measured result on the same first 50 dev records:

| Model | Default accuracy | Critic accuracy | Delta | Critic calls | Critic total tokens | Critic runtime | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpt-4o-mini` | 0.7135 | 0.6378 | -0.0757 | 185 | 700,373 | 6m 47s | Critic hurt accuracy |
| `gpt-4.1-mini` | 0.7297 | 0.7297 | +0.0000 | 185 | 722,619 | 7m 51s | Same accuracy, higher cost |
| `gpt-5-mini` | 0.7135 | 0.7189 | +0.0054 | 181 | 921,918 | 19m 23s; 4 no-answer rows | Tiny gain, poor cost/latency tradeoff |
| `gpt-5.4-nano` | 0.6973 | 0.6757 | -0.0216 | 185 | 732,440 | 5m 24s | Critic hurt accuracy |
| `gpt-5.4-mini` | 0.7838 | 0.7459 | -0.0379 | 185 | 717,733 | 5m 16s | Critic hurt accuracy |

Decision: the critic is useful as an experiment hook, but it should not be the default. Across five models it was never better than the default pipeline on this fixed slice. The sample failures show why: the critic often accepted plausible but dataset-inconsistent interpretations, such as inverse ratio direction or inclusive/exclusive year aggregation. This is a good reminder that an extra model call is not automatically a better control mechanism. The next version of the critic should be narrower: it should focus on known high-risk checks such as sign direction, numerator/denominator order, and answer scale, and it should be evaluated before being promoted.

## Faithfulness Judge

I added `judge-results`, a small LLM-as-judge command for explanation faithfulness. It reconstructs the source context for sampled evaluation rows and asks for a structured judgment with:

- verdict,
- evidence grounding score,
- arithmetic explanation score,
- prior-turn usage score,
- issues,
- rationale.

Sample run over 10 rows from the full-dev result:

| Metric | Value |
| --- | ---: |
| Judged rows | 10 |
| Faithful | 5 |
| Unfaithful | 5 |
| Average evidence grounding score | 3.5 / 5 |
| Average arithmetic explanation score | 3.0 / 5 |
| Average prior-turn usage score | 3.4 / 5 |

I would keep numeric exact match as the primary metric. The judge is a secondary diagnostic: it helps distinguish answers that are wrong but well-grounded from answers whose explanations cite the wrong evidence or hide a flawed calculation.

## Iteration From Error Analysis

Initial `gpt-4o-mini` dev-50:

| Version | Accuracy | Main issue |
| --- | ---: | --- |
| v1 | 0.6000 | Ratio/percent-change confusion and raw numeric history loss |
| v2 | 0.6757 | Improved after operation semantics + raw numeric history |
| v3 | 0.7243 | Improved after deterministic PlanReviewer on dev-50 |

Changes made after inspecting errors:

- Added explicit operation semantics to the system prompt.
- Stored prior answers as display answer plus raw numeric value.
- Added per-turn timeouts.
- Added deterministic `PlanReviewer`.
- Added `analyze-results` CLI for reproducible failure slicing.

The next iteration added a one-step repair loop for calculator-rejected plans and then ran the selected model across the full dev split. The selected `gpt-5.4-mini` pipeline reached `0.7604` accuracy over `1490` turns in the fresh current run. The remaining error profile shows that most misses are no longer schema or execution failures; they are harder interpretation errors such as wrong source value, wrong subtraction direction, percentage scale, or later-turn aggregation.

I also kept a fixed 10-case regression set made from representative failures. This is intentionally small and fast: it gives a stable smoke test for future prompt/model/reviewer changes before spending time and API cost on another full dev run.

The improvement loop:

```mermaid
flowchart LR
  A["Run eval"] --> B["Slice results"]
  B --> C["Inspect failures"]
  C --> D["Identify repeated failure mode"]
  D --> E["Apply targeted fix"]
  E --> F["Re-run same eval slice"]
  F --> A
```

## Code Walkthrough

| File | Role | Why it matters |
| --- | --- | --- |
| `src/models.py` | Dataset models and structured LLM schemas | Keeps the model output typed and testable |
| `src/data.py` | Dataset loading and profiling | Validates data early and supports reproducible dataset stats |
| `src/context.py` | Prompt context construction | Ensures prior turns and tables are included consistently |
| `src/llm.py` | OpenAI backend, heuristic backend, agent orchestration | Encapsulates model interaction and answer generation |
| `src/plan_review.py` | Deterministic guardrail for calculation plans | Fixes high-frequency semantic mistakes without another model call |
| `src/calculator.py` | Deterministic arithmetic tool | Prevents free-text math errors |
| `src/evaluation.py` | Async sequential evaluation | Preserves conversation state and supports bounded concurrency |
| `src/result_analysis.py` | JSONL result analysis | Makes report numbers reproducible |
| `src/regression.py` | Fixed representative regression cases | Protects known difficult cases during iteration |
| `src/judge.py` | LLM-as-judge evaluation | Scores explanation faithfulness on sampled rows |
| `src/main.py` | CLI | Makes the prototype usable from the command line |
| `tests/test_core.py` | Unit tests | Covers data loading, math, scoring, context, reviewer, repair behavior, and analyzer |

## How To Reproduce

Setup:

```bash
uv sync
export OPENAI_API_KEY="..."
```

Run tests:

```bash
uv run python -m unittest discover -s tests
uv run ruff check .
uv run mypy src
```

Profile dataset:

```bash
uv run main profile
```

Run an evaluation:

```bash
uv run main evaluate --split dev --limit 50 --backend openai --output-path outputs/dev_eval.jsonl
```

Run full dev evaluation:

```bash
uv run main evaluate --split dev --limit 421 --backend openai --model gpt-5.4-mini --output-path outputs/dev_full_gpt54mini.jsonl
```

Run the current full-dev baseline:

```bash
uv run main evaluate --split dev --limit 421 --backend openai --model gpt-4o-mini --output-path outputs/dev_full_gpt4omini.jsonl
```

Run the fixed regression set:

```bash
uv run main evaluate-regression --backend openai --output-path outputs/regression_eval.jsonl
```

Run the critic experiment:

```bash
uv run main evaluate --split dev --limit 50 --backend openai --model gpt-5.4-mini --use-llm-critic --output-path outputs/dev_critic_eval.jsonl
```

Judge explanation faithfulness:

```bash
uv run main judge-results outputs/dev_full_gpt54mini.jsonl --limit 20 --model gpt-4o-mini --output-path outputs/judgments.jsonl
```

Analyze results:

```bash
uv run main analyze-results outputs/dev_eval.jsonl --failure-limit 10
```

Run chat:

```bash
uv run main chat Single_JKHY/2009/page_28.pdf-3 --backend openai
```

## Engineering Practices Demonstrated

This implementation demonstrates:

- Typed data models with Pydantic.
- Structured LLM outputs instead of fragile text parsing.
- Deterministic tools for arithmetic.
- A model/backend abstraction so models can be compared.
- Async evaluation with bounded concurrency.
- Per-turn timeout for operational resilience.
- Evaluation output stored as JSONL.
- Reproducible result analyzer.
- A fixed regression set for representative failures.
- Optional LLM critic experiment with measured cost/quality tradeoff.
- LLM-as-judge command for explanation faithfulness.
- Per-turn trace fields for model calls, token usage, latency, and review actions.
- Unit tests for core logic.
- Linting and type checking.
- Clear separation of modules.
- Honest reporting of limitations and failure modes.

## Prototype vs Production Readiness

This implementation is intentionally scoped as a high-quality prototype over the cleaned ConvFinQA records. The task provides cleaned examples with financial text, tables, dialogue turns, and executed answers, so I focused the engineering effort on conversational reasoning, structured model output, deterministic calculation, evaluation, and error analysis.

That is different from a production financial document assistant. A production system would need to handle raw documents, variable file quality, operational monitoring, release gates, and user-facing reliability concerns.

| Area | Current prototype | Production-ready extension |
| --- | --- | --- |
| Input data | Uses cleaned ConvFinQA records with parsed text and tables | Add raw PDF/HTML/XLSX ingestion, OCR fallback, table extraction validation, and document normalization |
| Conversation state | Passes prior turns directly into context with raw numeric answers | Maintain a typed state store of selected metrics, periods, units, prior calculations, and user/session metadata |
| Reasoning control | Structured planner, deterministic reviewer, calculator, and one repair attempt | Add policy-driven fallback paths, model routing, human review hooks for low-confidence answers, and release-gated prompt changes |
| Observability | JSONL traces with latency, token usage, operations, review notes, critic notes, and repair notes | Export traces to an experiment dashboard with cost monitoring, prompt/model comparison, alerts, and drift tracking |
| Evaluation | Dev accuracy, slices, error categories, representative failures, regression set, and judge sample | Add CI evaluation gates, larger manually labelled failure sets, shadow evaluations, and versioned benchmark reports |
| Reliability | Unit tests, Mypy, Ruff, timeouts, structured errors | Add integration tests, load tests, retry/backoff policy, API service health checks, and rollback strategy |
| Security and deployment | Local `.env` configuration for the API key | Use a secret manager, audit logging, access controls, rate limits, deployment configs, and data retention policy |

The current code already records many of the signals a production system would need. I would not add a full tracing stack or raw-document ingestion inside this timebox unless the goal changed from prototype evaluation to deployed product delivery.

## Next Improvements

If I had more time, I would prioritize improvements in this order:

1. **Narrower critic**
   Replace the broad optional critic with targeted checks for numerator/denominator order, scale, aggregation boundaries, and sign-direction cases that cannot be resolved by the deterministic reviewer.

2. **Few-shot examples**
   Add examples for ratio vs percent-change, subtraction direction, and later-turn aggregation.

3. **Experiment dashboard**
   Send the existing trace fields to a dashboard so model, prompt, latency, token usage, structured-output validity, review notes, and eval result can be compared across runs.

4. **Manual error taxonomy calibration**
   The current fine labels are heuristic. Manually label a representative failure sample to separate source-value error, operation error, direction error, reference-resolution error, and aggregation error more reliably.

5. **State summarization**
   Maintain a compact typed state of prior selected metrics and raw answers, especially for later-turn aggregation questions.

6. **Larger faithfulness judging sample**
   Increase the judge sample size and compare judge labels against manual review to calibrate reliability.

## Limitations

- `wrong_value_or_operation` is split into heuristic fine labels, but those labels should be calibrated with manual review.
- The context packer is simple and may not be optimal for very large tables.
- There is lightweight per-row observability in JSONL, but no tracing or experiment dashboard integration yet.
- The current PlanReviewer handles only a few high-frequency operation mistakes.
- The repair loop is intentionally limited to one retry to control latency and cost.
- The LLM judge is useful for diagnostics, but a small sample should not be treated as a final quality score.

## Representative Failure Appendix

The table below lists 15 representative failures from the selected full-dev run. These are intentionally concrete because future improvements should be tied to observed errors, not broad guesses.

| Record / turn | Question shape | Gold | Predicted | Fine category | What to improve |
| --- | --- | ---: | ---: | --- | --- |
| `Double_AMAT/2013/page_18.pdf` / 3 | Same-year percentage from text | `0.18` | `18.0` | `percentage_scale` | Normalize explicit percent text to ratio-style gold scale |
| `Double_AES/2015/page_117.pdf` / 2 | Percentage change | `0.39282` | none | `no_numeric_answer` | Better divide-by-zero recovery and plan repair |
| `Double_PNC/2013/page_207.pdf` / 2 | Which value is higher | `no` | `345059` | `format_or_text_mismatch` | Detect comparison questions that require yes/no/text |
| `Double_RSG/2016/page_144.pdf` / 1 | Relation between two values | `4.0` | `0.25` | `inverse_ratio_error` | Check numerator/denominator direction |
| `Double_PM/2017/page_38.pdf` / 5 | Prior decline as percentage | `0.134` | `0.15533` | `ratio_or_percentage_semantics` | Improve denominator resolution from prior context |
| `Double_PM/2015/page_127.pdf` / 5 | Increase over previous year | `2636` | `-2636` | `direction_sign_error` | Add sign convention checks for increase/decrease wording |
| `Single_BLK/2014/page_119.pdf-4` / 5 | Portion due in next 36 months | `0.29293` | `1450` | `aggregation_error` | Distinguish amount aggregation from portion-of-total calculation |
| `Single_BLL/2007/page_47.pdf-1` / 5 | Years combined | `104` | `130` | `aggregation_error` | Resolve inclusive/exclusive year ranges from prior turns |
| `Single_IPG/2008/page_62.pdf-1` / 5 | Average per year | `4.26667` | `15.76667` | `source_value_or_operation_error` | Carry prior selected values as typed state |
| `Single_IPG/2008/page_93.pdf-3` / 5 | Multiply previous answer by 100 | `1.43416` | `-4.47958` | `source_value_or_operation_error` | Preserve raw prior-turn values and sign |
| `Double_CDNS/2012/page_30.pdf` / 5 | Difference between percentages | `-31.86` | `-0.3186` | `percentage_scale` | Track whether gold expects percent points or ratio |
| `Single_ADBE/2018/page_86.pdf-3` / 5 | Net change over base value | `-0.03065` | `0.10257` | `direction_or_delta_error` | Improve base-period resolution |
| `Single_DRE/2002/page_40.pdf-2` / 5 | Prior change as percentage | `1.11111` | `0.01111` | `percentage_scale` | Track ratio versus percentage-point expectations |
| `Single_ABMD/2006/page_75.pdf-1` / 5 | Percent decrease | `0.19495` | `-0.19495` | `direction_sign_error` | Clarify sign convention for decreases |
| `Double_AMAT/2014/page_18.pdf` / 5 | Total sales follow-up | `0.08571` | `8.75` | `aggregation_error` | Resolve whether question asks lookup or derived ratio |

## AI Use Disclosure

I used AI assistance as a development aid while completing this project. In particular, I used it to:

- Explore the dataset shape and likely failure modes.
- Compare design alternatives and decide on a structured planner plus deterministic calculator architecture.
- Draft parts of the Python implementation and documentation for review.
- Inspect evaluation failures and turn repeated patterns into targeted fixes.
- Improve the clarity of the report and README.

I made the final decisions about scope, model choice, evaluation metrics, default settings, and what to include in the report. I also reviewed the code paths and validated the implementation with unit tests, Ruff, Mypy, CLI smoke tests, and API-backed evaluations.
