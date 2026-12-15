import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

PROMPT_TEMPLATE = (
    "You are a function-calling assistant. Given the user query and available tools, "
    "respond ONLY with a valid JSON array of tool calls, each with \"name\" and \"arguments\" keys. "
    "Do not include any other text or markdown.\n\n"
    "Tools:\n{tools}\n\n"
    "Query:\n{query}\n\n"
    "Response:\n"
)


def _parse_json_field(value: Any) -> Any:
    """Parse a JSON-encoded string field, or return it as-is if already parsed."""
    if isinstance(value, str):
        return json.loads(value)
    return value


def format_row(row: Dict[str, Any], max_seq_length: int) -> Optional[Dict[str, Any]]:
    """Format a raw dataset row into {"prompt", "completion", "ground_truth"} or return None."""
    try:
        tools = _parse_json_field(row["tools"])
        answers = _parse_json_field(row["answers"])
        query = row["query"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return None

    if not isinstance(answers, list) or not isinstance(query, str):
        return None

    tools_str = json.dumps(tools, separators=(",", ":"))
    prompt = PROMPT_TEMPLATE.format(tools=tools_str, query=query)
    completion = json.dumps(answers, separators=(",", ":"))

    if len(prompt) + len(completion) > max_seq_length * 3:
        return None

    return {
        "prompt": prompt,
        "completion": completion,
        "ground_truth": answers,
    }


def prepare_datasets(
    rows: Iterable[Dict[str, Any]],
    config: Dict[str, Any],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter, format, shuffle, and split rows into train and eval datasets."""
    max_seq_length = int(config["max_seq_length"])
    train_samples = int(config["train_samples"])
    eval_samples = int(config["eval_samples"])

    formatted: List[Dict[str, Any]] = []
    for row in rows:
        item = format_row(row, max_seq_length=max_seq_length)
        if item is not None:
            formatted.append(item)

    rng = random.Random(seed)
    rng.shuffle(formatted)

    train_rows = formatted[:train_samples]
    eval_rows = formatted[train_samples : train_samples + eval_samples]
    return train_rows, eval_rows


def write_jsonl(records: Iterable[Dict[str, Any]], path: str) -> None:
    """Write records to a JSONL file, creating parent directories if needed."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration from disk."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str = "config.yaml") -> None:
    from datasets import load_dataset

    config = load_config(config_path)
    dataset = load_dataset(config["dataset_name"], split="train")
    train_rows, eval_rows = prepare_datasets(dataset, config, seed=42)

    paths = config["paths"]
    write_jsonl(train_rows, paths["train_file"])
    write_jsonl(eval_rows, paths["eval_file"])
    print(f"Wrote {len(train_rows)} train rows to {paths['train_file']}")
    print(f"Wrote {len(eval_rows)} eval rows to {paths['eval_file']}")


if __name__ == "__main__":
    main()
