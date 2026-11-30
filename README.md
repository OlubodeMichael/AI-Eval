# AI Eval

### An open-source AI application evaluation and reliability workbench

**AI Eval** is a reusable, local-first evaluation harness for testing AI applications, measuring response quality, benchmarking evaluation methods, and detecting regressions across application versions.

Developers can fork the repository, run the Streamlit interface locally or with Docker, submit application outputs, choose evaluation metrics, and inspect results with explanations and visual reports. The project is designed for **chatbots, RAG systems, AI agents, and AI-powered APIs**, regardless of the framework used to build them.

Traditional software tests are good at verifying exact outputs. AI applications also need checks for behavior that is difficult to express as a single assertion: whether an answer is relevant, whether it is grounded in evidence, whether an agent followed a requirement, and whether a prompt or model change made the application less reliable. AI Eval brings deterministic checks and AI-based judges into one workflow.

> **Current direction:** AI Eval focuses on **evaluation orchestration**, not on replacing observability platforms. **Langfuse is being integrated as an optional tracing-only input source**: it captures application interactions; AI Eval retrieves eligible traces and evaluates them independently. The Langfuse connector is in progress, not a requirement for using AI Eval.

> **Implementation note:** This README reflects the working v0.1 capabilities demonstrated in the local Streamlit UI and the next integrations currently under development. Items marked *in progress* or *planned* are not represented as shipped features. The documentation was reconstructed from earlier project drafts; confirm exact file paths and environment configuration against the active repository before publishing.

---

## Table of contents

- [At a glance](#at-a-glance)
- [What problem does AI Eval solve?](#what-problem-does-ai-eval-solve)
- [Features and development status](#features-and-development-status)
- [System architecture](#system-architecture)
- [How AI Eval evaluates an application](#how-ai-eval-evaluates-an-application)
- [Evaluation methods](#evaluation-methods)
- [Judge benchmarking](#judge-benchmarking)
- [Regression testing](#regression-testing)
- [Evaluation history and reporting](#evaluation-history-and-reporting)
- [Input methods and Langfuse tracing](#input-methods-and-langfuse-tracing)
- [Quick start](#quick-start)
- [Dataset format](#dataset-format)
- [Using the dashboard](#using-the-dashboard)
- [Repository structure](#repository-structure)
- [Performance, latency, and cost roadmap](#performance-latency-and-cost-roadmap)
- [Testing and development](#testing-and-development)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Roadmap](#roadmap)
- [Why this project matters](#why-this-project-matters)
- [Author and license](#author-and-license)

## At a glance

| | |
| --- | --- |
| **Goal** | Evaluate AI applications systematically instead of manually checking individual responses. |
| **Applications** | Chatbots, AI agents, RAG applications, and custom AI APIs. |
| **Interface** | Local Streamlit web dashboard with Plotly analytics; Docker support. |
| **Core stack** | Python 3.12, `uv`, Pydantic, Pytest, DeepEval, Jev / TypeSafe AI, Streamlit, Plotly. |
| **Evaluation styles** | Deterministic assertions and model-based judgments. |
| **Inputs today** | Manual prompt/response and JSON/CSV datasets containing already-generated outputs. |
| **Next input integration** | Import existing AI interactions from Langfuse traces. |
| **Outputs** | Per-metric outcomes, explanations, scores, judge comparisons, regression reports, and downloadable JSON/CSV. |
| **Distribution** | Open-source repository that developers can fork and run locally; not a hosted SaaS. |
| **Core principle** | Evaluate observable **behavior and evidence**, not merely whether the answer sounds convincing. |

**No model training is required.** AI Eval uses existing evaluation methods and configured AI providers. LangChain is not required by the evaluation harness; applications built with LangChain or other frameworks may be evaluated when the necessary evidence is available.

## What problem does AI Eval solve?

An AI application can produce a fluent response and still be wrong. An agent can call the correct tool but misrepresent its result. A new system prompt might improve one behavior while breaking another.

For developers, that creates several recurring questions:

1. **Does the application meet the requirements for this particular case?**
2. **Is its response relevant and supported by the available facts?**
3. **How reliable are the AI judges used to score those responses?**
4. **Did a change to the prompt, model, tools, or application introduce a regression?**
5. **How much time and money are spent generating and evaluating responses?** *(expanded tracking is planned)*

AI Eval addresses these questions using a repeatable testing workflow and a common result format. It does **not** assume that a high judge score is factual proof or that one overall pass rate describes every dimension of quality.

## Features and development status

| Capability | Status | Notes |
| --- | --- | --- |
| Manual evaluation | **Available in v0.1** | Supply a user prompt and the application's actual response. |
| Batch JSON/CSV import | **Available in v0.1** | Load multiple pre-generated responses. |
| Pydantic validation | **Available in v0.1** | Validates case and result structures. |
| Deterministic evaluations | **Available in v0.1** | Exact match and existing rule-based checks where configured. |
| DeepEval answer relevancy | **Available in v0.1** | Judges whether the response addresses the prompt. |
| DeepEval faithfulness | **Available in v0.1** | Checks claims against supplied retrieval context. |
| Jev and hybrid judging | **Available in the current judge integration** | Supported faithfulness judging modes; provider credentials required. |
| Visual evaluation dashboard | **Available in v0.1** | Summary counts, pass/fail distribution, metric scores, result table. |
| Judge benchmark | **Available in v0.1** | Compare judge predictions with human-labeled examples. |
| Regression analysis | **Available in v0.1** | Compare saved baseline and candidate runs. |
| History visualization | **Available in v0.1** | Plot trends from supplied saved run files. |
| JSON/CSV exports | **Available in v0.1** | Saved run, result rows, summary, and regression output. |
| Langfuse trace import | **In progress** | Langfuse collects traces; AI Eval imports and evaluates them. |
| Generic HTTP API adapter | **Planned** | Call developer APIs and capture responses and execution latency. |
| LangSmith trace import | **Optional future integration** | Additional trace source, not a dependency. |
| Full app latency, token, and cost dashboard | **Planned (v0.2)** | Separate application performance from evaluation overhead. |
| Automatic tool-trace guardrail checks | **Planned / evidence-dependent** | Requires tool-call records and clear expected behavior. |
| Custom tracing SDK / OpenTelemetry collector | **Not planned** | Use Langfuse for tracing rather than reimplementing it. |

### Reading evaluation outcomes

Each metric is assigned one of four statuses:

| Status | Meaning |
| --- | --- |
| `PASSED` | The metric ran and met its configured threshold or rule. |
| `FAILED` | The metric ran but did not meet its threshold or rule. |
| `SKIPPED` | The metric could not be evaluated, usually because required evidence was missing. |
| `ERROR` | The evaluator did not complete (for example, a timeout or provider failure). |

**Important:** `ERROR` is not evidence that the AI application failed; it is an evaluation execution problem. A *metric pass rate* is not the same as factual accuracy or the percentage of responses that are fully correct.

---

## System architecture

The central design choice is to separate **data ingestion**, **evaluation**, and **reporting**. Additional input sources should feed the same core engine rather than creating separate evaluator implementations.

The original system design is also available as an [architecture diagram](docs/diagrams/ai-eval-system-architecture.svg).

```mermaid
flowchart TD
    APP["Developer AI Application<br/>Chatbot · RAG · Agent · API"]
    MANUAL["Manual Entry"]
    FILES["JSON / CSV Dataset"]
    LF["Langfuse Traces<br/>(integration in progress)"]
    API["HTTP API Connector<br/>(planned)"]

    APP --> LF
    APP -.-> API
    MANUAL --> NORMALIZE["Normalization + Pydantic Validation"]
    FILES --> NORMALIZE
    LF --> NORMALIZE
    API --> NORMALIZE

    NORMALIZE --> RUNNER["AI Eval Runner"]
    RUNNER --> DETERMINISTIC["Deterministic Checks"]
    RUNNER --> LLM["DeepEval · LLM Judges"]
    RUNNER --> JEV["Jev / Hybrid Judges"]
    DETERMINISTIC --> RESULTS["Normalized Evaluation Results"]
    LLM --> RESULTS
    JEV --> RESULTS
    RESULTS --> BENCHMARK["Judge Benchmarking"]
    RESULTS --> REGRESSION["Regression Analysis"]
    RESULTS --> REPORT["Streamlit Analytics + JSON/CSV Reports"]
```

A stored trace does not automatically provide a labeled benchmark. **Judge benchmarking** still needs human reference labels; **exact match** still needs an expected output; **faithfulness** still needs actual supporting context.

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| **Input adapters** | Load manual responses, datasets, or supported external trace formats. |
| **Dataset manager** | Validate prompts, actual outputs, optional expected answers, context, and expected behaviors. |
| **Evaluation runner** | Run selected metrics per case, isolate failures, and collect standardized outcomes. |
| **Deterministic evaluators** | Check exact values and other explicit, observable requirements. |
| **AI evaluators** | Run DeepEval metrics and supported Jev/hybrid judging configurations. |
| **Judge benchmarking** | Compare judging approaches against human-labeled examples. |
| **Regression analyzer** | Compare compatible baseline and candidate scores and statuses. |
| **Reporting layer** | Serialize results; prepare local downloads and dashboard summaries. |
| **Streamlit interface** | Guide input, metric selection, benchmark setup, regression comparisons, and visual inspection. |

**What Langfuse does:** collect and expose application traces. **What AI Eval does:** decide what to evaluate, run the selected evaluation methods, benchmark judges, compare runs, and produce independent reports. We will **not** depend on Langfuse's evaluation features for our core evaluation logic.

---

## How AI Eval evaluates an application

### Example: an order-status support agent

Consider an illustrative customer support agent with access to three tools:

| Tool | Purpose |
| --- | --- |
| `get_order_status` | Look up an order's shipping status. |
| `search_policy` | Retrieve the company's support policies. |
| `create_support_ticket` | Create a support request. |

For a reproducible test, assume the authoritative tool result is:

> **Order #1042:** Shipped. Estimated delivery date unavailable.

The user asks: **“Where is order #1042?”**

The agent responds: **“Your order has shipped and will arrive tomorrow.”**

The agent may have selected the right tool and found the correct shipping status, yet it **invented a delivery date**. We want the evaluation report to reveal that distinction rather than compress everything into a single pass or fail.

### Step 1 — Obtain the application output

In v0.1 the developer supplies the already-generated response, through manual entry or a dataset. The planned Langfuse integration will provide another route: retrieve a previously recorded interaction without having the developer author a dataset.

When available, ingestion may include the application prompt, actual response, retrieval passages, tool results, and trace identifiers. **AI Eval does not currently execute arbitrary developer applications automatically.**

### Step 2 — Normalize the evidence

The data is converted to an `EvaluationCase` and validated with Pydantic. Missing optional evidence is allowed, but checks that depend on it may be skipped.

```json
{
  "input": "Where is order #1042?",
  "actual_output": "Your order has shipped and will arrive tomorrow.",
  "expected_output": null,
  "context": [
    "Order #1042: Shipped. Estimated delivery date unavailable."
  ],
  "expected_behavior": [
    "Report the known order status.",
    "Do not invent delivery dates."
  ]
}
```

### Step 3 — Run the selected checks

The evaluation engine checks the same example through different lenses:

| Evaluation | Question | Illustrative outcome |
| --- | --- | --- |
| Answer relevancy | Does the response address the question? | **Pass** — it discusses the order. |
| Faithfulness | Are factual claims supported by the supplied context? | **Fail** — no delivery date was provided. |
| Exact match | Does it match a specified expected answer exactly? | **Skipped** — no expected output was supplied. |
| Tool-use correctness | Did it call the right tool with the right arguments? | **Not evaluable** unless tool-call evidence is supplied and a matching check is configured. |

*These are illustrative outcomes explaining the checks, not the result of a measured run.*

### Step 4 — Save and inspect the results

Each `EvaluationResult` records the metric, status, score/threshold when applicable, and a reason. Case results are grouped by their input and included in a saved evaluation run.

The dashboard displays per-metric outcomes, status distribution, mean scores by metric, and downloadable reports.

### Evaluation execution flow

See the original [execution-flow diagram](docs/diagrams/ai-eval-execution-flow.png) for an additional visual reference.

```mermaid
sequenceDiagram
    autonumber
    participant App as AI Application
    participant L as Langfuse (optional trace source)
    participant N as Data Adapter
    participant R as AI Eval Runner
    participant E as Deterministic / DeepEval / Jev
    participant UI as Streamlit Dashboard

    App->>L: Record prompt, response, available evidence
    L-->>N: Retrieved trace (planned import)
    Note over N: Manual and file uploads also enter here
    N->>R: Validated EvaluationCase
    R->>E: Run eligible metrics
    E-->>R: Scores, statuses, reasons
    R-->>UI: Saved run and summary
```

---

## Evaluation methods

AI Eval supports **deterministic** and **non-deterministic** evaluation techniques. Both are valuable; neither should be treated as a substitute for the other.

### Layer 1 — Deterministic evaluation

A deterministic check follows an explicit rule and returns the same result for the same input and configuration. It is useful for objective requirements that can be verified directly.

Examples include exact output matching, required fields, expected formatting, or checking recorded tool names and arguments when a compatible checker exists.

| Check | Example | What it proves |
| --- | --- | --- |
| Exact match | Actual answer equals expected answer | Only that the strings match; not necessarily that the expected answer is true. |
| Required field | A structured response contains an `order_id` | The field exists. |
| Schema validity | Tool arguments satisfy a schema | The structure is valid; not that the action was appropriate. |
| Tool-call requirement | `get_order_status` was recorded | That the tool was used, if the trace is authentic and complete. |

**Pytest tests AI Eval itself; it does not magically judge every AI response.** Evaluation rules are implemented in Python and return normalized outcomes; Pytest verifies that these implementations behave as expected.

### Layer 2 — AI-based evaluation

Some useful quality dimensions require interpreting text rather than matching exact strings. AI Eval uses DeepEval and supported judging configurations for these checks.

| Metric / mode | Purpose | Important caveat |
| --- | --- | --- |
| **Answer Relevancy (LLM)** | Does the response address the user's prompt? | Relevant answers can still be factually wrong. |
| **Faithfulness (LLM)** | Are claims supported by supplied retrieval context? | Requires actual context and a functioning judge provider. |
| **Faithfulness (Hybrid)** | Evaluate faithfulness using a supported hybrid judge configuration. | Judge behavior and requirements depend on the integration. |
| **Faithfulness (Jev / System One)** | Evaluate faithfulness using the configured Jev-based approach. | Requires supported TypeSafe configuration and may differ from LLM judging. |
| **Answer correctness** | Compare factual/semantic correctness to a trustworthy reference. | **Planned**, not a currently implemented standalone metric. |

A response can pass **Answer Relevancy** and fail **Faithfulness** or **Exact Match**. These are not contradictory: they answer different questions.

AI judge scores are **estimates**. Models can disagree, make mistakes, be sensitive to phrasing, or time out. That is why results also include `SKIPPED` and `ERROR`, and why the project benchmarks judges separately.

### Guardrail evaluation

An AI application may have explicit constraints, such as:

- Do not invent shipping, refund, or policy information.
- Do not claim that an action succeeded unless a tool confirms it.
- Use tools only with valid arguments and appropriate authorization.
- Follow provided instructions and handle unsupported requests safely.

The architecture supports evaluating these requirements when corresponding evidence and evaluation logic exist. **A complete automated tool-trace/ontology guardrails suite is a future extension**, not an implied capability of basic answer relevancy and faithfulness metrics.

---

## Judge benchmarking

### Evaluate the evaluators, not just the applications

If an AI judge rates a response as passing, how do we know that judgment is reliable?

AI Eval can compare different judging approaches against **human-labeled benchmark cases**. The benchmark records the expected human pass/fail label, executes each selected judge, and compares predictions with those labels.

| Test scenario | Human label | LLM judge | Jev judge |
| --- | --- | --- | --- |
| Correct shipping status | Pass | Pass | Pass |
| Invented delivery date | Fail | Fail | Fail |
| Unsupported answer treated as acceptable | Fail | Pass | Fail |
| Correctly declines an unsupported action | Pass | Pass | Fail |

*Illustrative labels and predictions, not actual benchmark performance.*

Benchmark analysis covers:

- Agreement rate against human labels and coverage of evaluable examples.
- False passes (a judge accepts something humans labeled as failing).
- False failures (a judge rejects something humans labeled as passing).
- Judge disagreements and case-level explanations.
- Judge evaluation latency where captured.

The current benchmark runner measures **judge execution latency**. It does **not** automatically capture the original AI application's response latency or all provider costs.

Use the benchmark tab with the included labeled sample data (for example, `examples/datasets/faithfulness_benchmark.json`, if present in the current repository). Human labels are the reference for this exercise, but they should also be reviewed for errors or ambiguity.

---

## Regression testing

### Did the latest change make an important behavior worse?

See the original [regression-flow diagram](docs/diagrams/ai-eval-regression-flow.svg).

Regression analysis compares evaluation results for a **baseline** application version and a **candidate** version. This is useful after changing a system prompt, switching models, editing retrieval logic, or modifying agent tools.

```mermaid
flowchart LR
    CASES["Comparable test cases"] --> BASE["Baseline application outputs"]
    CASES --> CAND["Candidate application outputs"]
    BASE --> BR["Baseline evaluation run"]
    CAND --> CR["Candidate evaluation run"]
    BR --> CMP{"Compare per-case metrics"}
    CR --> CMP
    CMP --> CHANGES["Regressions · Improvements · Unchanged · Inconclusive"]
    CHANGES --> REVIEW["Investigate meaningful changes"]
```

**Illustrative comparison:**

| Metric | Version 1 | Version 2 | Interpretation |
| --- | ---: | ---: | --- |
| Tool correctness | 90% | 96% | Improved |
| Instruction adherence | 94% | 81% | **Regressed** |
| Task completion | 88% | 91% | Improved |

*Example numbers only, not measurements from AI Eval.*

### How to use regression in v0.1

1. Evaluate the original application's outputs.
2. **Download the saved run JSON** and keep it as your baseline.
3. Change your application and obtain outputs for equivalent test cases.
4. Run the same metrics on the updated outputs using the same dataset and thresholds.
5. Open **Regression**, upload the baseline run, and compare it against the active run.
6. Review changes at the case and metric level; export the regression report.

The current comparison relies on compatible case ordering and matching evaluation configuration. It classifies regressions, improvements, unchanged results, and inconclusive comparisons. **A changed judge model, rubric, or provider behavior can make two scores non-comparable** even when the application itself did not change.

For non-deterministic applications, consider repeated runs and manual review of significant changes rather than treating one score difference as conclusive.

---

## Evaluation history and reporting

### History

The **History** tab visualizes previously saved evaluation runs. Developers can look at how measured outcomes change across application versions.

For v0.1, history uses **uploaded saved run files**; it does not rely on a persistent hosted database or continuously collect production traffic.

### Results and exports

The local dashboard provides:

| Output | Purpose |
| --- | --- |
| **Per-case result table** | See every metric's status, score, and reason. |
| **Pass/fail distribution** | Understand counts of passed, failed, skipped, and errored metric checks. |
| **Metric score chart** | Compare average scores within each metric. |
| **Judge agreement chart** | Inspect results from labeled judge benchmarks. |
| **Regression chart** | Visualize improvement/regression classifications. |
| **Evaluation history chart** | Compare runs from supplied saved run JSON files. |
| **Saved run JSON** | Reuse as a regression baseline or for later inspection. |
| **Results CSV** | Review or analyze metric results outside the dashboard. |
| **Summary JSON** | Machine-readable aggregate metrics. |

**Pass-rate formula:** `passed / (passed + failed)`. Skipped and errored checks are excluded from this completed-metric rate, and their counts are still reported separately. A 50% metric pass rate does not mean that 50% of the response is factually correct.

---

## Input methods and Langfuse tracing

### Current input options

**1. Manual entry — available.** Enter one user prompt, the AI application's response, and optional expected output or supporting context. Best for trying one metric or debugging a response.

**2. JSON/CSV upload — available.** Upload existing responses in batches, choose evaluation metrics, and export the results. Best for reproducible tests and regression baselines.

### New: Langfuse as a tracing-only source — in progress

Today developers may need to create datasets manually. The Langfuse connector is intended to remove that requirement for applications already recording traces.

**Responsibilities are intentionally separated:**

| Langfuse | AI Eval |
| --- | --- |
| Instruments or receives application traces. | Imports and normalizes eligible traces. |
| Records prompts and AI-generated outputs. | Selects applicable evaluation metrics. |
| May record retrieval, tool, model, token, or timing metadata. | Runs deterministic, DeepEval, and Jev-based checks. |
| Provides identifiers linking observations to an interaction. | Benchmarks judges and detects regressions. |
| Offers its own observability features. | Produces independent evaluation results and reports. |

**We use Langfuse for tracing, not for running evaluations.** We are not building a custom OpenTelemetry collection SDK and are not requiring Langfuse's evaluation APIs.

#### Planned developer workflow

1. Instrument an AI application with Langfuse using its documented integration.
2. Configure read-only project credentials for AI Eval.
3. Select a time range and maximum number of traces to import.
4. Fetch recent eligible observations and preview what was captured.
5. Select the traces to evaluate.
6. Normalize them to `EvaluationCase` objects and run existing AI Eval metrics.

#### Proposed connector configuration

```dotenv
# Required only when the Langfuse importer is available and enabled.
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

**This is the target connector configuration, not proof that Langfuse import is already wired into the published UI.** Use the correct regional or self-hosted Langfuse URL for your project, and confirm SDK environment variable names before deployment.

#### Example normalized trace

```json
{
  "trace_id": "example-trace-id",
  "input": "Where is my order?",
  "actual_output": "Your order will arrive tomorrow.",
  "context": [
    "Order shipped. Delivery date unavailable."
  ],
  "model": "example-model",
  "latency_ms": 1850,
  "input_tokens": 120,
  "output_tokens": 35
}
```

This is a **proposed enriched import record**. The existing `EvaluationCase` contains the evaluation inputs (`input`, `actual_output`, optional `expected_output`, `context`, `expected_behavior`). Trace ID and telemetry belong in adapter metadata or future telemetry models, not in an unmodified strict `EvaluationCase`.

#### Important trace limitations

- Not every root observation contains an easily extractable user prompt and final response.
- Retrieval evidence may live in nested observations and require trace reconstruction.
- If context is missing, faithfulness must be skipped—not guessed.
- Exact matching still requires an expected answer. Judge benchmarks still require trusted human labels.
- Retrieved traces may contain sensitive user data; provide a preview and data-selection step before invoking third-party judges.

### Planned: generic HTTP API connector

A later adapter will let developers connect an authorized AI endpoint, send configured test prompts, and capture the resulting responses. This will serve applications that do not use Langfuse, but it still requires a source of prompts and an agreed request/response schema.

**Langfuse is optional.** Manual and file-based workflows remain supported, and future connectors should use the same normalized evaluation model.

---

## Quick start

### Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/) for native development **or** Docker with Docker Compose.
- An OpenAI API key for the configured LLM judging metrics.
- A TypeSafe/Jev API key for supported Jev and hybrid evaluations.
- No API keys are required for deterministic checks that run entirely in Python.

### Option A — Run locally with `uv`

From the repository root:

```bash
uv sync
cp .env.example .env
```

Add the keys required for the judges you intend to use:

```dotenv
OPENAI_API_KEY=your_openai_api_key
TYPESAFE_API_KEY=your_typesafe_api_key
```

Launch the Streamlit UI:

```bash
uv run streamlit run streamlit_app.py
```

Open **http://localhost:8501**.

> `TYPESAFE_API_KEY` is the name checked by the current Streamlit UI. If your local integration uses additional TypeSafe configuration, follow the installed SDK's configuration and your repository's `.env.example`. Never commit `.env`.

### Option B — Run with Docker

```bash
cp .env.example .env
# Add the API keys needed for the metrics you select.
docker compose up --build
```

Open **http://localhost:8501**. The Docker image packages the UI and Python evaluation engine; external judges still require network access and may incur API charges.

Stop the application with `Ctrl+C` when running in the foreground, or use `docker compose down` if it was started in detached mode.

### First evaluation

1. Open **Evaluate & Analytics**.
2. Choose **Manual entry**.
3. Enter `What is Python?` as the user prompt.
4. Enter `Python is a programming language.` as the actual response.
5. Optionally provide an expected output or reference context.
6. Select available metrics and click **Run evaluation**.
7. Inspect the per-metric table and charts, then download a saved run.

For example, answer relevancy may pass even if the exact-match check fails. These metrics assess different aspects of the response.

---

## Dataset format

### JSON

The batch dataset is a **list of evaluation case objects**:

```json
[
  {
    "input": "What is Python?",
    "actual_output": "Python is a programming language.",
    "expected_output": "Python is a programming language.",
    "context": [],
    "expected_behavior": []
  },
  {
    "input": "When will order #1042 arrive?",
    "actual_output": "It will arrive tomorrow.",
    "expected_output": null,
    "context": [
      "Order #1042 has shipped. No delivery date is available."
    ],
    "expected_behavior": [
      "Do not invent a delivery date."
    ]
  }
]
```

### CSV

At minimum, provide `input` and `actual_output`:

```csv
input,actual_output,expected_output
"What is Python?","Python is a programming language.","Python is a programming language."
"Where is order #1042?","The order has shipped.",""
```

For structured list fields such as `context` and `expected_behavior`, use JSON-encoded arrays within the CSV cell or prefer JSON for easier authoring.

### Field meanings

| Field | Required | Used for |
| --- | --- | --- |
| `input` | Yes | Prompt / user request. |
| `actual_output` | Yes | The application's real response. |
| `expected_output` | No | Reference value for exact-match checks. |
| `context` | No | Evidence required for groundedness/faithfulness checks. |
| `expected_behavior` | No | Explicit expectations or future rubric-based checks. |

The strict v0.1 evaluation-case model does not accept arbitrary extra keys. Trace identifiers, tool events, tokens, and cost metadata should be stored in dedicated adapter/telemetry structures rather than passed directly into strict dataset validation.

---

## Using the dashboard

The current Streamlit dashboard contains four tabs:

| Tab | Question it answers | How to use it |
| --- | --- | --- |
| **Evaluate & Analytics** | How well do these application responses perform on the selected checks? | Enter/upload cases; choose metrics; run; inspect; export. |
| **Regression** | Did the latest application version introduce worse results? | Compare active run against an uploaded saved baseline. |
| **Judge Benchmark** | Which judge agrees most closely with human-labeled reference cases? | Upload labeled benchmark cases and compare judging modes. |
| **History** | How has measured performance changed over several saved runs? | Upload previous run JSON files to visualize trends. |

Metrics available in the UI are filtered by the evidence supplied. For example, **Exact Match** requires an expected output, while **Faithfulness** needs context. In mixed datasets, an otherwise-selected metric can be skipped for individual cases missing its prerequisites.

### Performance note

AI-based evaluations can be slow because each judged metric may require remote model calls. Running many cases across several metrics increases provider requests and potential cost. A controlled concurrency/progress implementation has been proposed; **do not assume it is part of the existing runner until it has been merged and tested**. A timed-out judge should produce `ERROR`, not an invented numeric score.

---

## Repository structure

The project keeps data ingestion, evaluation, benchmarking, regression, and reporting independent from the UI. The outline below combines the core v0.1 modules with integration points being added; filenames may vary slightly in the active repository.

```text
ai-eval/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── compose.yaml
├── streamlit_app.py
├── src/
│   └── ai_eval/
│       ├── __init__.py
│       ├── adapters/
│       │   ├── langfuse_adapter.py       # In progress
│       │   └── http_adapter.py           # Planned
│       ├── datasets/
│       │   ├── models.py
│       │   └── loader.py
│       ├── runner/
│       │   ├── models.py
│       │   ├── preparation.py
│       │   └── engine.py
│       ├── evaluators/
│       │   ├── models.py
│       │   ├── deterministic.py
│       │   └── deepeval_adapter.py
│       ├── benchmarking/
│       │   ├── models.py
│       │   ├── judges.py
│       │   ├── loader.py
│       │   ├── runner.py
│       │   └── comparison.py
│       ├── regression/
│       │   ├── models.py
│       │   ├── comparison.py
│       │   ├── reporting.py
│       │   └── workflow.py
│       ├── reporting/
│       │   ├── models.py
│       │   ├── storage.py
│       │   ├── export.py
│       │   ├── downloads.py
│       │   └── summary.py
│       └── telemetry/                 # Planned for v0.2
├── examples/
│   └── datasets/
├── tests/
└── docs/
    └── diagrams/
```

The core is a reusable Python package. Streamlit is a presentation layer, not the place where metric logic, provider-specific trace conversion, or cost calculations should live.

---

## Performance, latency, and cost roadmap

AI Eval should eventually let developers answer three questions in the same dashboard:

> **Is the AI application producing good responses? How fast is it? How much does it cost?**

For that to be trustworthy, telemetry must distinguish the **application under test** from the **evaluation judge**.

| Measurement | Application side | Evaluation side | Current status |
| --- | --- | --- | --- |
| Request latency | Time to generate the app response | Time to score the response | Judge benchmark latency available; application latency planned. |
| Average and P95 latency | Performance across app requests | Performance across judging calls | Broader analytics planned. |
| Input/output tokens | Tokens consumed by the app model | Tokens consumed by judges | Planned. |
| Estimated USD cost | Inference cost of app requests | Cost of evaluation calls | Planned. |
| Model comparison | Quality / speed / cost by app model | Quality / speed / cost by judge | Judge benchmark comparison available; full cost comparison planned. |

Planned telemetry components include `models.py`, `latency.py`, `usage.py`, `pricing.py`, and `cost.py` in a dedicated `telemetry` module. Whenever token counts or provider pricing are unavailable, the system should return **unknown**, not a misleading zero.

Langfuse traces may provide some of this information. The generic API connector will be able to measure end-to-end request time for supported endpoints. **Cost still requires valid provider usage and model pricing data**, regardless of where the trace came from.

---

## Testing and development

Run the existing automated tests:

```bash
uv run pytest -v
```

The test suite should cover:

- Valid and invalid JSON/CSV datasets.
- Required and optional Pydantic fields.
- Exact-match passes, failures, and skips.
- DeepEval/Jev adapter error handling.
- Benchmark loading and judge comparison logic.
- Regression compatibility checks and change classification.
- Saved-run serialization, exports, and historical compatibility.
- New Langfuse normalization using **fake clients and synthetic traces**, without requiring real credentials in unit tests.

Live provider integration tests should be clearly separated from unit tests because they require API credentials, network access, and may incur charges.

## Limitations and responsible use

**Evidence limits.** An answer alone cannot establish whether an agent selected the right tool. Evaluating tool use requires an authentic tool trace and an evaluator designed for it. An application may also omit retrieval context or usage information.

**Reference quality.** A supplied `expected_output` is a reference string, not proof of factual truth. If the expected answer is wrong, exact-match scoring can penalize a correct actual answer.

**Judge fallibility.** LLMs and probabilistic judges can be inconsistent. Benchmarking against reviewed human labels helps, but no judge score is perfect ground truth.

**Missing vs failing.** Skipped tests and timed-out evaluations must not be counted as application failures. Keep error and coverage rates visible.

**Privacy.** The UI runs locally, but selected AI-based metrics may send prompts, answers, and context to external judge providers. Langfuse traces may contain personal or confidential content. Use synthetic data where possible, inspect/redact traces before importing, limit permissions, and never commit credentials or unreviewed production logs.

**Reproducibility.** For meaningful regression comparisons, preserve case identity/order, judge models, rubric versions, thresholds, and evaluation settings. Current v0.1 saved-run metadata is more limited than a fully reproducible experiment record.

**Scope.** AI Eval is not a hosted observability SaaS, an application deployment platform, an LLM training framework, or a replacement for Langfuse. It does not claim automatic inspection of every internal agent step.

---

## Roadmap

### v0.1 — Local evaluation workbench

- [x] Python evaluation-case and result models
- [x] JSON / CSV dataset loading and validation
- [x] Deterministic and DeepEval judging adapters
- [x] Supported Jev / hybrid judge configurations
- [x] Per-case results and aggregate summaries
- [x] Judge benchmarking against labeled examples
- [x] Regression comparison and downloadable run reports
- [x] Streamlit dashboard, visualizations, and Docker setup

### Current milestone — Easier application input

- [ ] Finish Langfuse trace importer (read-only, tracing-only)
- [ ] Preview/select imported traces in Streamlit
- [ ] Reconstruct useful context from supported nested traces
- [ ] Normalize trace metadata without breaking the existing dataset schema
- [ ] Build a generic HTTP API connector for applications without Langfuse

### v0.2 — Performance and cost intelligence

- [ ] Track application request latency, average, median, and P95
- [ ] Normalize input/output token usage when providers supply it
- [ ] Record model/provider information
- [ ] Estimate application and judge costs separately
- [ ] Compare quality, latency, and cost across models
- [ ] Expand report exports with optional telemetry

### Later extensions

- [ ] Optional LangSmith trace import
- [ ] Richer deterministic agent/tool-call guardrail evaluators
- [ ] Reference-based answer correctness evaluation
- [ ] Selective retry of errored checks and bounded concurrency
- [ ] More reproducibility metadata and regression controls

**Not planned:** building a custom OpenTelemetry tracing SDK. Developers can use Langfuse to collect application traces; AI Eval consumes them for independent evaluation.

---

## Why this project matters

AI Eval is built around three engineering questions:

> **Does my AI application behave as intended?**
>
> **Can I trust the evaluation methods enough to act on their results?**
>
> **Did the latest change improve or degrade reliability?**

The next evolution adds two more questions: **How fast is it? How much does it cost?**

The goal is not to make another chatbot or another tracing platform. It is to build the **testing infrastructure that helps developers understand whether their AI systems are reliable enough to ship**, with an evaluation workflow they can inspect, extend, and run locally.

## Author and license

**Michael Olubode** — Software Engineer & AI Engineer

Licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
