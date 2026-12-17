import argparse
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from text_classification_paired_traces import benchmark, meta_harness
from text_classification_paired_traces.traces import (
    COMPARISON_FILE,
    PREDICTIONS_FILE,
    compare_predictions,
    identify_examples,
    prediction_rows,
    read_predictions,
    validation_is_complete,
    write_validation,
)


EXAMPLES = [
    {"input": "Which label fits A?", "target": "a"},
    {"input": "Which label fits B?", "target": "b"},
]


def prediction(answer, correct, **metadata):
    return {"prediction": answer, "was_correct": correct, "metadata": metadata}


class TraceTests(unittest.TestCase):
    def test_comparison_pairs_by_id_and_keeps_both_kinds_of_flip(self):
        parent = prediction_rows(
            identify_examples(EXAMPLES), [prediction("b", False), prediction("b", True)]
        )
        child = prediction_rows(
            identify_examples(list(reversed(EXAMPLES))),
            [prediction("a", False), prediction("a", True, retry_triggered=True, retry_recovered=True)],
        )
        comparison = compare_predictions("fewshot_all", parent, child)
        fixed, = comparison["wrong_to_right"]
        regressed, = comparison["right_to_wrong"]
        self.assertEqual(comparison["parent_correct"], comparison["child_correct"])
        self.assertEqual(fixed["expected_answer"], "a")
        self.assertEqual(fixed["parent_predicted_answer"], "b")
        self.assertEqual(fixed["child_predicted_answer"], "a")
        self.assertTrue(fixed["child_retry_triggered"])
        self.assertEqual(regressed["expected_answer"], "b")
        self.assertFalse(regressed["child_retry_triggered"])

    def test_duplicate_rows_get_distinct_ids_and_misaligned_splits_fail(self):
        duplicates = identify_examples([EXAMPLES[0], EXAMPLES[0]])
        self.assertNotEqual(duplicates[0][0], duplicates[1][0])
        self.assertEqual(duplicates[0][0], identify_examples(EXAMPLES)[0][0])
        with self.assertRaisesRegex(ValueError, "example IDs"):
            compare_predictions("fewshot_all", {"row-a": {}}, {"row-b": {}})

    def test_baseline_bundles_write_empty_comparison_and_preserve_retry_flags(self):
        rows = prediction_rows(
            identify_examples(EXAMPLES),
            [prediction("a", True, focused_retry=True), prediction("a", False, retry_attempted=False)],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.json"
            write_validation(path, {"accuracy": 0.5, "total": 2}, rows, {})
            self.assertEqual(read_predictions(path.with_name(PREDICTIONS_FILE)), rows)
            self.assertEqual(json.loads(path.with_name(COMPARISON_FILE).read_text()), {})
            self.assertTrue(validation_is_complete(path, 2, parent=None))
            self.assertFalse(validation_is_complete(path, 2, parent="fewshot_all"))
            path.with_name(PREDICTIONS_FILE).unlink()
            self.assertFalse(validation_is_complete(path, 2, parent=None))
        first, second = rows.values()
        self.assertTrue(first["retry_triggered"])
        self.assertEqual(second["retry_flags"], {"retry_attempted": False})


class WiringTests(unittest.TestCase):
    def test_launcher_passes_same_seed_parent_path_to_local_worker(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(benchmark, "SEEDS", [42, 99]),
        ):
            root = Path(tmp)
            model = {"model": "provider/solver"}
            for seed in (42, 99):
                parent = benchmark.run_dir(root, "USPTO", "fewshot_all", "solver", seed)
                parent.mkdir(parents=True)
                (parent / PREDICTIONS_FILE).touch()
            runs, pending, _ = benchmark.build_val_runs(
                root, [("variant", "agents/variant.py")], ["USPTO"], [model], parent="fewshot_all"
            )
            self.assertEqual(pending, 2)
            for _, cmd in runs:
                self.assertIn("text_classification_paired_traces.inner_loop", cmd)
                seed = int(cmd[cmd.index("--seed") + 1])
                parent_arg = Path(cmd[cmd.index("--parent-predictions") + 1])
                self.assertEqual(
                    parent_arg,
                    benchmark.run_dir(root, "USPTO", "fewshot_all", "solver", seed) / PREDICTIONS_FILE,
                )
                self.assertNotIn("--test-output", cmd)

    def test_stale_baseline_score_without_traces_is_requeued(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(benchmark, "SEEDS", [42]),
        ):
            root = Path(tmp)
            baseline = benchmark.run_dir(root, "USPTO", "no_memory", "solver", 42)
            baseline.mkdir(parents=True)
            (baseline / "val.json").write_text('{"accuracy": 0.5, "total": 25}')
            runs, pending, done = benchmark.build_val_runs(
                root, [("no_memory", "agents/no_memory.py")], ["USPTO"], [{"model": "solver"}]
            )
            self.assertEqual((pending, done), (1, 0))
            self.assertIn("--force", runs[0][1])
            self.assertNotIn("--parent-predictions", runs[0][1])

    def test_baseline_only_entry_point_never_calls_proposer(self):
        model = benchmark.MODELS[0]["model"]
        model_short = benchmark.get_model_short_name(model)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            calls = []

            def fake_benchmark(args):
                calls.append(args)
                if args[0] == "--memory":
                    name = args[1]
                    examples = [{"input": str(i), "target": "a"} for i in range(25)]
                    rows = prediction_rows(
                        identify_examples(examples), [prediction("a", True) for _ in examples]
                    )
                    val = benchmark.run_dir(
                        meta_harness.LOGS_DIR, "USPTO", name, model_short, 42
                    ) / "val.json"
                    write_validation(val, {"accuracy": 1.0, "total": 25}, rows, {})
                return subprocess.CompletedProcess(args, 0, "", "")

            args = argparse.Namespace(
                model=model, run_name="test", fresh=False, skip_baseline=False,
                iterations=0, propose_timeout=1, test=False,
            )
            with (
                patch.multiple(
                    meta_harness, EVOLVE_DIR=directory, AGENTS_DIR=directory / "agents", SEEDS=[42],
                ),
                patch.object(meta_harness, "get_dataset_sizes", return_value=(50, 25, 50)),
                patch.object(meta_harness, "run_benchmark", side_effect=fake_benchmark),
                patch.object(meta_harness, "propose_codex") as proposer,
                redirect_stdout(io.StringIO()),
            ):
                meta_harness.run_evolve(args)
                proposer.assert_not_called()
            self.assertEqual([args[1] for args in calls if args[0] == "--memory"], [
                "no_memory", "fewshot_all",
            ])
            self.assertTrue(all("--test" not in args for args in calls))


if __name__ == "__main__":
    unittest.main()
