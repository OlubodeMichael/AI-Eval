# AI Eval

AI Eval is an open-source, local-first toolkit for evaluating
AI application responses.

Run deterministic checks, use AI judges, compare evaluation
results, and detect regressions through a Streamlit interface.

![AI Eval local system architecture](docs/diagrams/ai-eval-system-architecture.png)

## Features

- Deterministic evaluation
- Answer relevancy and faithfulness evaluation with DeepEval
- Jev and hybrid judge evaluation through the benchmarking module
- Human-labeled judge benchmarking
- JSON and CSV dataset loading
- Batch evaluation
- Saved evaluation baselines
- Regression detection
- CSV and JSON reports
- Local Streamlit UI
- Docker support

## Requirements

- Docker with Docker Compose
- API credentials for optional AI-based evaluation

Python installation is not required when using Docker.

## Quick Start

1. Clone the repository and enter the project directory.

2. Create a local environment file:

```bash
cp .env.example .env
```

3. Add API credentials to `.env` if you want AI-based
   evaluations. Deterministic checks work without keys.

4. Start AI Eval:

```bash
docker compose up --build -d
```

5. Open http://localhost:8501

The interface is bound to `127.0.0.1`. It has no authentication,
so it is meant for your own machine rather than a public server.

Stop the application with:

```bash
docker compose down
```

| Action | Command |
| --- | --- |
| Start | `docker compose up --build -d` |
| Status | `docker compose ps` |
| Logs | `docker compose logs -f` |
| Stop | `docker compose down` |

## Example Dataset

Save as `sample.json`:

```json
[
  {
    "input": "What is Python?",
    "actual_output": "Python is a programming language.",
    "expected_output": "Python is a programming language.",
    "context": []
  }
]
```

Upload this file through the web interface and select
the Exact Match evaluator.

## Regression Testing

1. Evaluate the original application version.
2. Download its saved run JSON.
3. Evaluate the updated application using the same test cases.
4. Upload the previous saved run as a baseline.
5. Review regressions and download the comparison report.

## Local Development

Install dependencies:

```bash
uv sync --locked --dev
```

Run tests:

```bash
uv run pytest -v
```

Start Streamlit:

```bash
PYTHONPATH=src uv run streamlit run streamlit_app.py
```

## Current Limitations

- Developers provide their application's responses.
  AI Eval does not automatically execute their application.
- LLM judge results may vary between runs.
- Exact judge configuration is not yet saved with run metadata.
- Cost tracking is not implemented.
- No hosted service or user authentication.
- The tool is intended for local development.

Configured AI judges may receive the prompts and responses you
submit. Do not send sensitive data without reviewing the provider's
data handling.

## Author

**Michael Olubode**
Software Engineer · AI Engineer

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
