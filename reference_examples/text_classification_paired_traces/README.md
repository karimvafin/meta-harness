# Text Classification with Paired Validation Traces

This Meta-Harness reference example gives the proposer example-level validation feedback and compares each candidate with its evaluated parent. It uses the text classification benchmark, shared datasets, and existing baseline implementations. Its local configuration starts with the same USPTO split sizes and solver as the smoke run.

## Run the baselines and evolve

```bash
cd reference_examples/text_classification_paired_traces
uv sync
uv run python meta_harness.py --run-name paired-uspto --iterations 0
uv run python meta_harness.py --run-name paired-uspto --iterations 1
```

The first command after installation evaluates `no_memory` and `fewshot_all` and writes their validation artifacts. The second resumes the same run and asks Codex for three candidates. Use the solver credentials for your configured model and your usual Codex CLI authentication. With the supplied configuration this means `VULTR_INFERENCE_API_KEY` for the solver. The shared solver cache can reuse completions for identical prompts while writing the artifacts for this example.

Use the same run name to continue the search. If you change the model, dataset sizes, or seeds, use a new run name. Logs are scoped by run name. Candidate modules in `agents/` are shared among named runs, so give new candidates unique names and run one proposer at a time in this checkout.

## Validation artifacts

Each harness writes these files under `logs/<run>/<dataset>/<harness>/<model>/`. Nondefault seeds use a `_seedN` model-directory suffix.

| File | Contents |
| --- | --- |
| `val.json` | Aggregate validation scores and run metadata |
| `val_predictions.jsonl` | One row per validation example with a stable ID, input, expected answer, harness-returned prediction, correctness, retry flags, and evaluator metrics when available |
| `parent_comparison.json` | The declared parent's name, matched example count, correct totals, and `wrong_to_right` and `right_to_wrong` lists |

Candidates declare their lineage using `base_system` in `pending_eval.json`. When a harness has no parent, including both baselines, its comparison is `{}`. Comparisons require identical example IDs for the same dataset, model and seed. A retry-capable candidate should return the boolean `retry_triggered` in its prediction metadata.

The proposer instructions are in [the local skill](.claude/skills/meta-harness/SKILL.md). They let the proposer diagnose errors from validation traces and direct it to use training or synthetic examples when implementing and testing candidate logic. The input datasets are shared files in the sibling example. Keep test outcomes outside the search process.

After choosing your harnesses, finalize the named run with `uv run python meta_harness.py --run-name paired-uspto --test`. Test evaluation writes aggregate scores under the run's `results/` directory and freezes that run against further evolution. The supplied seed-42 configuration selects the same 50 USPTO test examples as the smoke run. Use a disjoint test subset for an independent confirmation.

## Provider-free checks

```bash
PYTHONPATH=.. uv run python -m unittest discover -s tests -v
```
