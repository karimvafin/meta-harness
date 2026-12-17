"""Task evaluation and validation artifacts for the paired-trace example."""

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from text_classification.inner_loop import (
    JSONLLogger,
    _get_eval_kwargs,
    _unpack_eval_result,
    make_result,
    run_inner_loop,
)

from .memory_system import MemorySystem
from .traces import (
    compare_predictions,
    identify_examples,
    prediction_rows,
    read_predictions,
    validation_is_complete,
    write_validation,
)


def evaluate_memory(
    memory: MemorySystem,
    examples: list[dict[str, Any]],
    check_answer: Callable[..., bool],
    max_workers: int = 32,
) -> dict[str, Any]:
    """Evaluate without updating (parallel)."""
    if not examples:
        return {
            "accuracy": 0.0,
            "correct": 0,
            "total": 0,
            "predictions": [],
            "avg_prompt_len": 0,
        }

    def predict_one(idx: int, ex: dict[str, Any]) -> tuple:
        pred, metadata = memory.predict(ex["input"])
        prompt_info = memory.get_last_prompt_info()
        prompt_len = prompt_info.get("prompt_len") or 0
        prompt_text = prompt_info.get("prompt_text") or ""
        # Injected context = full prompt - test input (remainder is template + memory context)
        context_len = max(0, prompt_len - len(ex["input"])) if prompt_len else 0
        raw = check_answer(pred, ex["target"], **_get_eval_kwargs(ex))
        ok, metrics = _unpack_eval_result(raw)
        result = {
            "prediction": pred,
            "target": ex["target"],
            "was_correct": ok,
            "prompt_len": prompt_len,
            "context_len": context_len,
            "prompt_text": prompt_text,
            "metadata": metadata,
        }
        if metrics:
            result["metrics"] = metrics
        return idx, result

    results = [None] * len(examples)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(examples))) as exe:
        futures = {exe.submit(predict_one, i, ex): i for i, ex in enumerate(examples)}
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result

    correct = sum(1 for r in results if r["was_correct"])
    context_lens = [r["context_len"] for r in results]
    avg_context_len = int(sum(context_lens) / len(context_lens)) if context_lens else 0
    return {
        "accuracy": correct / len(examples),
        "correct": correct,
        "total": len(examples),
        "predictions": results,
        "avg_context_len": avg_context_len,
    }


def load_memory_system(path: str, llm) -> MemorySystem:
    """Load a memory system from a file path.

    Accepts paths like:
    - 'agents/no_memory.py'
    - 'agents/my_candidate.py'
    - 'no_memory' (searches built-in and generated agents)
    """
    import importlib
    import inspect

    # Handle short names (without directory)
    if "/" not in path and not path.endswith(".py"):
        try:
            return load_memory_system(f"agents/{path}.py", llm)
        except (ModuleNotFoundError, ValueError):
            raise ValueError(f"Memory system '{path}' not found in agents") from None

    module_path = path.replace("/", ".").replace(".py", "")
    module = importlib.import_module(f".{module_path}", package=__package__)
    candidates = [
        obj for _, obj in inspect.getmembers(module, inspect.isclass)
        if obj.__module__ == module.__name__
        and issubclass(obj, MemorySystem)
        and not inspect.isabstract(obj)
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one concrete MemorySystem defined in {path}")
    return candidates[0](llm=llm)


def load_config() -> dict:
    """Load config from config.yaml."""
    import yaml

    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    from text_classification.data import ALL_TASKS, load_dataset_splits, load_dataset_splits_3way

    # Load config from YAML
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Run inner loop with memory system")
    parser.add_argument("--memory", default="agents/no_memory.py")
    parser.add_argument("--dataset", required=True, help=f"Options: {ALL_TASKS}")
    parser.add_argument("--seed", type=int, default=cfg["inner_loop"]["seed"])
    parser.add_argument("--model", default=None, help="Model to use (overrides config)")
    parser.add_argument(
        "--api-base", default=None, help="API base URL (overrides config)"
    )
    parser.add_argument(
        "--mode",
        default=cfg["inner_loop"].get("mode", "online"),
        choices=["online", "offline"],
        help="Training mode: online (predict->feedback->update) or offline (train with labels->eval)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=cfg["inner_loop"].get("num_epochs", 1),
        help="Number of epochs for offline mode (ignored in online mode)",
    )
    parser.add_argument(
        "--num-train", type=int, default=None, help="Override num_train from config"
    )
    parser.add_argument(
        "--num-val", type=int, default=None, help="Override num_val from config"
    )
    parser.add_argument(
        "--num-test", type=int, default=None, help="Override num_test from config"
    )
    parser.add_argument(
        "--temperature", type=float, default=cfg["inner_loop"].get("temperature"),
        help="LLM temperature (overrides model default)",
    )
    # New output args: split val/test into separate files
    parser.add_argument(
        "--save-memory",
        default=None,
        help="Write memory state to this path after training",
    )
    parser.add_argument(
        "--load-memory",
        default=None,
        help="Load memory state from this path (skip training)",
    )
    parser.add_argument(
        "--val-output", default=None, help="Write val results JSON here"
    )
    parser.add_argument(
        "--test-output", default=None, help="Write test results JSON here"
    )
    parser.add_argument("--parent-name", help="Name of the evaluated validation parent")
    parser.add_argument("--parent-predictions", type=Path, help="Parent validation JSONL")
    parser.add_argument("--log", default=None, help="Path for JSONL training log")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.parent_name or args.parent_predictions:
        if not (args.parent_name and args.parent_predictions and args.val_output):
            parser.error("A parent requires --parent-name, --parent-predictions and --val-output")

    # Resolve dataset sizes: CLI args > per-dataset overrides > defaults
    ds = cfg["dataset"]
    ds_overrides = ds.get("overrides", {}).get(args.dataset, {})
    num_train = (
        args.num_train
        if args.num_train is not None
        else ds_overrides.get("num_train", ds["num_train"])
    )
    num_val = (
        args.num_val
        if args.num_val is not None
        else ds_overrides.get("num_val", ds["num_val"])
    )
    num_test = (
        args.num_test
        if args.num_test is not None
        else ds_overrides.get("num_test", ds["num_test"])
    )

    eval_val = args.val_output is not None
    eval_test = args.test_output is not None
    if eval_val and num_val <= 0:
        parser.error("Validation tracing requires --num-val to be positive")
    if (eval_val or eval_test) and not args.force:
        val_complete = not eval_val or validation_is_complete(
            Path(args.val_output), num_val, args.parent_name
        )
        test_complete = not eval_test or Path(args.test_output).is_file()
        memory_complete = not args.save_memory or Path(args.save_memory).is_file()
        if val_complete and test_complete and memory_complete:
            print("Already complete, skipping")
            raise SystemExit(0)

    print(f"Loading dataset: {args.dataset}", flush=True)
    if num_val > 0:
        train_examples, val_examples, test_examples, evaluator = (
            load_dataset_splits_3way(
                args.dataset,
                num_train=num_train,
                num_val=num_val,
                num_test=num_test,
                shuffle_seed=args.seed,
            )
        )
        print(
            f"Train: {len(train_examples)}, Val: {len(val_examples)}, Test: {len(test_examples)}",
            flush=True,
        )
    else:
        train_examples, test_examples, evaluator = load_dataset_splits(
            args.dataset,
            num_train=num_train,
            num_test=num_test,
            shuffle_seed=args.seed,
        )
        val_examples = []
        print(f"Train: {len(train_examples)}, Test: {len(test_examples)}", flush=True)

    identified_val = identify_examples(val_examples) if eval_val else []
    parent_predictions = None
    if args.parent_predictions:
        parent_predictions = read_predictions(args.parent_predictions)
        if parent_predictions.keys() != {example_id for example_id, _ in identified_val}:
            parser.error(f"Parent {args.parent_name!r} was evaluated on different validation examples")

    from .llm import LLM

    # Resolve model/api_base: CLI args > first entry in config models list
    if args.model:
        model = args.model
    elif cfg.get("models"):
        model = cfg["models"][0]["model"]
    else:
        raise ValueError(
            "No model specified. Use --model or set 'models' in config.yaml"
        )
    # Cloud models (gemini/, openrouter/) don't use api_base
    _is_cloud = model.startswith(("gemini/", "openrouter/"))
    if args.api_base:
        api_base = args.api_base
    elif _is_cloud:
        api_base = None
    elif cfg.get("models"):
        api_base = cfg["models"][0].get("api_base")
    else:
        api_base = None
    il = cfg["inner_loop"]
    max_workers = il.get("max_workers", 32)
    llm = LLM(
        model=model,
        api_base=api_base,
        temperature=args.temperature,
        max_workers=max_workers,
    )
    memory = load_memory_system(path=args.memory, llm=llm)
    memory_name = Path(args.memory).stem

    eval_interval = (
        il["eval_interval"] if il["eval_interval"] > 0 else len(train_examples) + 1
    )
    checkpoint_steps = set(range(0, len(train_examples) + 1, eval_interval))
    checkpoint_steps.add(len(train_examples) - 1)
    logger = JSONLLogger(args.log, checkpoint_steps=checkpoint_steps)
    logger.log(
        "meta",
        dataset=args.dataset,
        memory=memory_name,
        model=model,
        seed=args.seed,
        mode=args.mode,
        num_epochs=args.num_epochs if args.mode == "offline" else None,
        start_time=datetime.now().isoformat(),
    )

    train_correct = 0
    run_start = time.time()

    if args.load_memory:
        # Skip training — load saved memory state
        state = Path(args.load_memory).read_text()
        memory.set_state(state)
        print(f"Loaded memory state from {args.load_memory}", flush=True)
        train_acc = 0.0
    else:
        # Training loop
        mode_str = f"mode={args.mode}" + (
            f" epochs={args.num_epochs}" if args.mode == "offline" else ""
        )
        print(
            f"[0/{len(train_examples)}] {mode_str} {time.time() - run_start:.1f}s",
            flush=True,
        )

        if args.mode == "offline":
            chunk_results = run_inner_loop(
                memory,
                train_examples,
                evaluator,
                batch_size=il["batch_size"],
                max_workers=max_workers,
                logger=logger,
                step_offset=0,
                mode="offline",
                num_epochs=args.num_epochs,
                val_examples=val_examples if val_examples else None,
                skip_train_eval=not eval_test,
            )
            train_correct = chunk_results["correct"]
            print(
                f"[{len(train_examples)}/{len(train_examples)}] {time.time() - run_start:.1f}s",
                flush=True,
            )
        else:
            for chunk_start in range(0, len(train_examples), eval_interval):
                chunk_end = min(chunk_start + eval_interval, len(train_examples))
                chunk_results = run_inner_loop(
                    memory,
                    train_examples[chunk_start:chunk_end],
                    evaluator,
                    batch_size=il["batch_size"],
                    max_workers=max_workers,
                    logger=logger,
                    step_offset=chunk_start,
                    mode="online",
                )
                train_correct += chunk_results["correct"]
                print(
                    f"[{chunk_end}/{len(train_examples)}] {time.time() - run_start:.1f}s",
                    flush=True,
                )

        train_acc = train_correct / len(train_examples) if train_examples else 0.0

        # Save memory state after training
        if args.save_memory:
            Path(args.save_memory).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_memory).write_text(memory.get_state())
            print(f"Saved memory state to {args.save_memory}", flush=True)

    # Eval: only run what's requested
    val_preds = []
    test_preds = []
    avg_context_len = 0

    if eval_val and eval_test:
        combined = evaluate_memory(
            memory, val_examples + test_examples, evaluator, max_workers=max_workers
        )
        avg_context_len = combined["avg_context_len"]
        val_preds = combined["predictions"][: len(val_examples)]
        test_preds = combined["predictions"][len(val_examples) :]
    elif eval_val:
        result = evaluate_memory(memory, val_examples, evaluator, max_workers=max_workers)
        avg_context_len = result["avg_context_len"]
        val_preds = result["predictions"]
    elif eval_test:
        result = evaluate_memory(memory, test_examples, evaluator, max_workers=max_workers)
        avg_context_len = result["avg_context_len"]
        test_preds = result["predictions"]

    val_result = make_result(val_preds) if val_preds else None
    test_result = make_result(test_preds) if test_preds else None

    val_acc = val_result["accuracy"] if val_result else None
    test_acc = test_result["accuracy"] if test_result else None

    runtime = time.time() - run_start
    llm_usage = llm.get_usage()

    logger.log(
        "done",
        train_acc=round(train_acc, 4),
        train_correct=train_correct,
        train_total=len(train_examples),
        val_acc=round(val_acc, 4) if val_acc is not None else None,
        test_acc=round(test_acc, 4) if test_acc is not None else None,
        runtime_seconds=round(runtime, 2),
        memory_context_chars=avg_context_len,
        llm_calls=llm.total_calls,
        llm_input_tokens=llm.total_input_tokens,
        llm_output_tokens=llm.total_output_tokens,
    )

    # Print summary
    summary = f"Done: train={train_acc:.0%}"
    if val_acc is not None:
        summary += f" val={val_acc:.0%}"
    if test_acc is not None:
        summary += f" test={test_acc:.0%}"
    summary += f" time={runtime:.1f}s"
    print(summary, flush=True)

    # Build common metadata for output JSON
    def _build_output(result_dict: dict) -> dict:
        return {
            "accuracy": result_dict["accuracy"],
            "correct": result_dict["correct"],
            "total": result_dict["total"],
            "dataset": args.dataset,
            "memory": args.memory,
            "model": model,
            "seed": args.seed,
            "mode": args.mode,
            "num_epochs": args.num_epochs if args.mode == "offline" else None,
            "timestamp": datetime.now().isoformat(),
            "runtime_seconds": round(runtime, 2),
            "memory_context_chars": avg_context_len,
            "llm_calls": llm_usage["calls"],
            "llm_input_tokens": llm_usage["input_tokens"],
            "llm_output_tokens": llm_usage["output_tokens"],
            "llm_total_tokens": llm_usage["total_tokens"],
        }

    if args.val_output and val_result:
        rows = prediction_rows(identified_val, val_preds)
        comparison = (
            compare_predictions(args.parent_name, parent_predictions, rows)
            if parent_predictions is not None else {}
        )
        write_validation(Path(args.val_output), _build_output(val_result), rows, comparison)
        print(f"Saved val results to {args.val_output}", flush=True)

    if args.test_output and test_result:
        Path(args.test_output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.test_output, "w") as f:
            json.dump(_build_output(test_result), f, indent=2)
        print(f"Saved test results to {args.test_output}", flush=True)
