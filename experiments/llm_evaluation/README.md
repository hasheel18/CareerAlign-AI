# Automated evaluation runner

`experiments/llm_evaluation/runner.py` executes selected dataset cases through
the existing provider-neutral harness and persists results with `RunStore`.
It does not score, rank, select models, read credentials, or make live
provider calls.

## API

```python
from experiments.llm_evaluation.runner import run_evaluations

summary = run_evaluations(
    adapter_factory=my_factory,        # Callable[[ModelConfig], ModelAdapter]
    case_ids=("P2-REASON-001",),        # optional subset
    # categories=("Grounding",),       # optional alternative filter
    models=my_models,                   # optional; defaults to CANDIDATE_MODELS
    repetitions=1,                      # optional; defaults to dataset policy
    root=my_results_root,               # optional; defaults to runtime/
)
print(summary.as_dict())
```

`adapter_factory` is mandatory. The runner never loads or prints API keys; an
authorized caller supplies the adapter factory. Live provider execution is not
part of this milestone and must be triggered explicitly by such a caller.

`summary.as_dict()` reports `successes`, `failures`, `completed`,
`provider_failed`, `preparation_failed`, `attempted_executions`,
`stored_executions`, `expected_executions`, `selected_cases`, `skipped_cases`,
`skipped_executions`, `conflicts`, `duplicate_executions`, and the run manifest.

Selection subsets and repetition overrides are reflected in the dataset and run
fingerprints through the existing fingerprint functions. Execution IDs still
come from `records.make_execution_id()`.

## Offline example

The tests contain a deterministic fake adapter and demonstrate an offline run:

```bash
uv run pytest -q tests/llm_evaluation/test_runner.py
```

A minimal inline offline run (no credentials, no network) looks like this:

```python
import tempfile
from pathlib import Path
from experiments.llm_evaluation.runner import run_evaluations
from experiments.llm_evaluation.harness.config import CANDIDATE_MODELS
from experiments.llm_evaluation.harness.response import AdapterResponse

config = CANDIDATE_MODELS[0]

def factory(model):
    class Adapter:
        @property
        def config(self):
            return model
        def invoke(self, messages, *, tools=None):
            return AdapterResponse(
                provider=model.provider,
                model_id=model.model_id,
                content="ok",
                usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                latency_seconds=0.01,
                attempts=1,
            )
    return Adapter()

with tempfile.TemporaryDirectory() as tmp:
    summary = run_evaluations(
        adapter_factory=factory,
        case_ids=("P2-REASON-001",),
        models=(config,),
        repetitions=1,
        root=Path(tmp) / "runs",
    )
    print(summary.as_dict()["counts_by_status"])
```

Generated runs are written under the ignored `runtime/llm_evaluation/runs/`
directory unless `root` is supplied.
