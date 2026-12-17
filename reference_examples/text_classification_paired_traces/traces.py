"""Validation trace serialization and exact parent-child comparisons."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

PREDICTIONS_FILE = "val_predictions.jsonl"
COMPARISON_FILE = "parent_comparison.json"


def identify_examples(examples: list[dict]) -> list[tuple[str, dict]]:
    """Identify rows independently of the harness and validation shuffle order."""
    occurrences = Counter()
    identified = []
    for example in examples:
        payload = json.dumps([example["input"], example["target"]], ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        occurrences[digest] += 1
        identified.append((f"{digest}:{occurrences[digest]}", example))
    return identified


def prediction_rows(
    identified: list[tuple[str, dict]], predictions: list[dict]
) -> dict[str, dict]:
    rows = {}
    for (example_id, example), prediction in zip(identified, predictions, strict=True):
        metadata = prediction.get("metadata") or {}
        retry_flags = {
            key: value
            for key, value in metadata.items()
            if isinstance(key, str) and isinstance(value, bool)
            and ("retry" in key or "retried" in key)
        }
        retry_triggered = retry_flags.get("retry_triggered")
        if retry_triggered is None:
            retry_triggered = any(
                value for key, value in retry_flags.items()
                if key in {"retry", "retried", "retry_attempted", "retry_used"}
                or key.endswith("_retry")
            )
        rows[example_id] = {
            "example_id": example_id,
            "input": example.get("raw_question") or example["input"],
            "expected_answer": example["target"],
            "predicted_answer": prediction["prediction"],
            "was_correct": prediction["was_correct"],
            "retry_triggered": retry_triggered,
            "retry_flags": retry_flags,
            "metrics": prediction.get("metrics", {}),
        }
    return rows


def read_predictions(path: Path) -> dict[str, dict]:
    indexed = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            example_id = row["example_id"]
            if example_id in indexed or not isinstance(row["was_correct"], bool):
                raise ValueError(f"Invalid validation prediction for {example_id} in {path}")
            indexed[example_id] = row
    return indexed


def compare_predictions(parent_name: str, parent: dict, child: dict) -> dict:
    if parent.keys() != child.keys():
        raise ValueError(f"Validation example IDs for parent {parent_name!r} and child differ")
    fixed = []
    regressed = []
    for example_id, after in child.items():
        before = parent[example_id]
        if before["was_correct"] == after["was_correct"]:
            continue
        flips = fixed if after["was_correct"] else regressed
        flips.append({
            "example_id": example_id,
            "input": after["input"],
            "expected_answer": after["expected_answer"],
            "parent_predicted_answer": before["predicted_answer"],
            "child_predicted_answer": after["predicted_answer"],
            "parent_retry_triggered": before["retry_triggered"],
            "child_retry_triggered": after["retry_triggered"],
        })
    return {
        "parent": parent_name,
        "matched_examples": len(child),
        "parent_correct": sum(row["was_correct"] for row in parent.values()),
        "child_correct": sum(row["was_correct"] for row in child.values()),
        "wrong_to_right": fixed,
        "right_to_wrong": regressed,
    }


def validation_is_complete(val_path: Path, expected: int, parent: str | None) -> bool:
    if expected <= 0:
        return False
    try:
        result = json.loads(val_path.read_text(encoding="utf-8"))
        rows = read_predictions(val_path.with_name(PREDICTIONS_FILE))
        comparison = json.loads(val_path.with_name(COMPARISON_FILE).read_text(encoding="utf-8"))
        if not isinstance(comparison, dict) or not isinstance(result["accuracy"], (int, float)):
            return False
        if expected != len(rows) or expected != result["total"]:
            return False
        if parent is None:
            return comparison == {}
        return comparison["parent"] == parent and comparison["matched_examples"] == expected
    except (OSError, ValueError, KeyError, TypeError):
        return False


def write_validation(
    val_path: Path,
    result: dict,
    rows: dict[str, dict],
    comparison: dict,
) -> None:
    """Publish the score last so an interrupted write can be retried."""
    val_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.unlink(missing_ok=True)
    _replace(val_path.with_name(PREDICTIONS_FILE), "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows.values()
    ))
    _replace(val_path.with_name(COMPARISON_FILE), json.dumps(comparison, indent=2) + "\n")
    _replace(val_path, json.dumps(result, indent=2) + "\n")


def _replace(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
