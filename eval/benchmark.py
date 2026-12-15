"""Benchmark evaluation script for baseline and fine-tuned tool-calling models."""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from unsloth import FastLanguageModel
import transformers

transformers.logging.set_verbosity_error()


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_eval_dataset(eval_file: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(eval_file, "r", encoding="utf-8") as f:
        content = f.read().strip()
        if not content:
            return rows
        if content.startswith("["):
            return json.loads(content)
        for line in content.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_json_object(text: Any) -> Optional[Any]:
    if isinstance(text, (dict, list)):
        return text
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def extract_tool_name(obj: Any) -> Optional[str]:
    if not isinstance(obj, dict):
        return None
    if "name" in obj and isinstance(obj["name"], str):
        return obj["name"]
    if "tool" in obj and isinstance(obj["tool"], str):
        return obj["tool"]
    func = obj.get("function")
    if isinstance(func, dict) and isinstance(func.get("name"), str):
        return func["name"]
    return None


def format_prompt(row: Dict[str, Any], tokenizer: Any) -> str:
    if "prompt" in row and isinstance(row["prompt"], str):
        return row["prompt"]
    if "messages" in row and isinstance(row["messages"], list):
        return tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
    if "text" in row and isinstance(row["text"], str):
        return row["text"]
    raise ValueError("Eval row must contain 'prompt', 'messages', or 'text'.")


def evaluate_prediction(pred_text: str, ground_truth: Any) -> Tuple[bool, bool, bool]:
    pred_obj = parse_json_object(pred_text)
    gt_obj = parse_json_object(ground_truth)

    valid_json = pred_obj is not None
    if not valid_json or gt_obj is None:
        return valid_json, False, False

    pred_name = extract_tool_name(pred_obj)
    gt_name = extract_tool_name(gt_obj)
    tool_name_match = pred_name is not None and pred_name == gt_name
    exact_ast_match = pred_obj == gt_obj
    return valid_json, tool_name_match, exact_ast_match


def load_model_and_tokenizer(config: Dict[str, Any], mode: str) -> Tuple[Any, Any]:
    model_name = (
        config["base_model"]
        if mode == "baseline"
        else config["training"]["output_dir"]
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=config["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def run_benchmark(config: Dict[str, Any], mode: str) -> Dict[str, Any]:
    eval_rows = load_eval_dataset(config["paths"]["eval_file"])
    model, tokenizer = load_model_and_tokenizer(config, mode)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions: List[Dict[str, Any]] = []
    valid_json_count = 0
    tool_name_count = 0
    exact_ast_count = 0

    total = len(eval_rows)
    for idx, row in enumerate(eval_rows):
        prompt = format_prompt(row, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        generated_tokens = outputs[0][prompt_len:]
        pred_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        ground_truth = row["ground_truth"]
        valid_json, tool_name_match, exact_ast_match = evaluate_prediction(
            pred_text, ground_truth
        )

        valid_json_count += int(valid_json)
        tool_name_count += int(tool_name_match)
        exact_ast_count += int(exact_ast_match)

        predictions.append(
            {
                "index": idx,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "prediction": pred_text,
                "valid_json": valid_json,
                "tool_name_match": tool_name_match,
                "exact_ast_match": exact_ast_match,
            }
        )

        done = idx + 1
        if done % 10 == 0 or done == total:
            print(
                f"[eval:{mode}] {done}/{total} done "
                f"(valid_json={valid_json_count}/{done}, "
                f"exact_ast={exact_ast_count}/{done})",
                flush=True,
            )

    total = len(eval_rows)
    return {
        "mode": mode,
        "total_examples": total,
        "valid_json_rate": (valid_json_count / total) if total else 0.0,
        "tool_name_accuracy": (tool_name_count / total) if total else 0.0,
        "exact_ast_match": (exact_ast_count / total) if total else 0.0,
        "predictions": predictions,
    }


def save_metrics(results: Dict[str, Any], output_path: str) -> None:
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def generate_comparison_report(
    baseline_path: str, finetuned_path: str, report_path: str
) -> None:
    if not (os.path.exists(baseline_path) and os.path.exists(finetuned_path)):
        return

    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline = json.load(f)
    with open(finetuned_path, "r", encoding="utf-8") as f:
        finetuned = json.load(f)

    parent_dir = os.path.dirname(report_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    lines = [
        "# Model Evaluation Comparison Report",
        "",
        "| Metric | Baseline | Fine-tuned | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]

    for metric in ("valid_json_rate", "tool_name_accuracy", "exact_ast_match"):
        b_val = baseline.get(metric, 0.0)
        f_val = finetuned.get(metric, 0.0)
        delta = f_val - b_val
        lines.append(
            f"| `{metric}` | {b_val:.2%} | {f_val:.2%} | {delta:+.2%} |"
        )

    lines.extend(["", "## Before vs. After Failure-to-Fix Examples", ""])

    b_preds = baseline.get("predictions", [])
    f_preds = finetuned.get("predictions", [])
    fixed_examples = [
        (b, f)
        for b, f in zip(b_preds, f_preds)
        if not b.get("exact_ast_match", False) and f.get("exact_ast_match", False)
    ][:3]

    if not fixed_examples:
        lines.append("No failure-to-fix examples found.")
    else:
        for i, (b_ex, f_ex) in enumerate(fixed_examples, start=1):
            lines.extend(
                [
                    f"### Example {i} (Index {b_ex.get('index', i - 1)})",
                    "",
                    "**Ground Truth:**",
                    "```json",
                    json.dumps(b_ex.get("ground_truth"), indent=2)
                    if isinstance(b_ex.get("ground_truth"), (dict, list))
                    else str(b_ex.get("ground_truth")),
                    "```",
                    "",
                    "**Baseline Prediction (Failed):**",
                    "```",
                    str(b_ex.get("prediction", "")),
                    "```",
                    "",
                    "**Fine-tuned Prediction (Fixed):**",
                    "```",
                    str(f_ex.get("prediction", "")),
                    "```",
                    "",
                ]
            )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tool-calling benchmark.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "finetuned"],
        required=True,
        help="Evaluation mode: baseline or finetuned.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration YAML file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    results = run_benchmark(config, args.mode)

    output_path = (
        config["paths"]["baseline_metrics"]
        if args.mode == "baseline"
        else config["paths"]["finetuned_metrics"]
    )
    save_metrics(results, output_path)

    generate_comparison_report(
        config["paths"]["baseline_metrics"],
        config["paths"]["finetuned_metrics"],
        config["paths"]["report_file"],
    )


if __name__ == "__main__":
    main()
