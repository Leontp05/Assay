# Assay

**pytest for prompts, with a dashboard, regression detection, and a judge you can actually trust.**

> *"Assay": the test a metallurgist runs to find out how pure a metal really is. Assay does the same for your prompts and models.*

Assay is a local-first framework for evaluating LLM features. You describe evals as plain YAML that lives next to your code, run them across models and providers, and get a pass/fail table, stored history, and statistically sound regression detection.

```bash
pip install assaykit          # coming to PyPI; until then, install from source (below)
assay init
assay run suites/my_eval.yaml
```

```yaml
name: my-eval

providers:
  - openai:gpt-4o-mini

defaults:
  temperature: 0
  repeats: 3

cases:
  - id: refund-policy
    input: "Can I get a refund after 45 days?"
    assert:
      - type: contains
        value: "30 days"
      - type: max-length
        value: 500
```

## Status

Under active development. What works today:

- **Suite loader** with validation and errors that point at the exact field
- **Providers:** OpenAI, Anthropic, Ollama (OpenAI-compatible APIs work too)
- **Deterministic assertions:** `equals`, `contains`, `not-contains`, `regex`, `json-schema`,
  `json-path-equals`, `max-length`, `latency-under`, `cost-under`
- **Async runner** with a concurrency cap, retries with exponential backoff, and repeats
- **CLI** with a pass/fail table and failure reasons
- **Cost and latency** tracked per result

Planned, in order: response cache and SQLite storage, LLM-judge and semantic assertions, run
comparison and baselines, regression detection (Fisher's exact test with Benjamini–Hochberg
correction), the dashboard, CI integration, and judge calibration.

## Install from source

Requires Python 3.11+.

```bash
git clone https://github.com/Leontp05/Assay.git
cd Assay
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Try it without an API key

```bash
assay run examples/suites/demo_fake.yaml
```

This uses the built-in `fake` provider, so you can see the report format before wiring up a real model.

## Using a real model

Export the key for the provider you want, then name it in the suite as `provider:model`:

| Provider id | Environment variable | Notes |
|---|---|---|
| `openai:gpt-4o-mini` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` overrides the endpoint |
| `anthropic:claude-3-5-haiku-latest` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` overrides the endpoint |
| `ollama:llama3.1` | none | `OLLAMA_BASE_URL` defaults to `http://localhost:11434/v1` |

Compare models side by side by listing several, or override a suite on the command line:

```bash
assay run examples/suites/support_bot.yaml
assay run examples/suites/support_bot.yaml --models openai:gpt-4o-mini,anthropic:claude-3-5-haiku-latest
assay run examples/suites/support_bot.yaml --repeat 5 --tag policy --verbose
```

`assay run` exits with code 1 when anything fails, so it can gate a CI job.

## Writing a suite

| Key | Meaning |
|---|---|
| `name`, `description` | Labels for reports |
| `providers` | List of `provider:model` ids |
| `defaults` | `temperature`, `repeats`, `system_prompt`, `max_tokens`, `concurrency`, `retries` |
| `cases[]` | Each has an `id`, optional `tags`, an `input`, and at least one assertion under `assert` |

`input` is a single user message, or a list of `{role, content}` messages for a conversation.
Any string value can be pulled from a file with `file://path/relative/to/the/suite`.

Settings resolve as **CLI flags > suite `defaults` > environment (`ASSAY_*`) > built-in defaults**.

### Assertions

| Type | Fields | Passes when |
|---|---|---|
| `equals` | `value` | Output equals `value` (surrounding whitespace ignored) |
| `contains` | `value` | Output includes `value` |
| `not-contains` | `value` | Output does not include `value` |
| `regex` | `value` | Output matches the regular expression |
| `json-schema` | `schema` | Output parses as JSON and validates against the schema |
| `json-path-equals` | `path`, `value` | The first match of the JSON path equals `value` |
| `max-length` | `value` | Output is at most `value` characters |
| `latency-under` | `value` | The call took at most `value` milliseconds |
| `cost-under` | `value` | The call cost at most `value` USD |

Costs come from a small price table in `src/assaykit/pricing.py`. Models that are not listed report
a cost of 0, so add yours if you rely on `cost-under`.

## Development

```bash
pytest -q        # tests
ruff check .     # lint
mypy             # type check
```

## Security notes

- API keys are read from the environment only. `.env` files are git-ignored, and keys are redacted
  from error messages.
- Suite files are treated as untrusted: YAML is loaded safely and `file://` references cannot
  escape the suite's directory.

## License

MIT. See [LICENSE](LICENSE).
