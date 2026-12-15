import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.prepare_data import load_config, prepare_datasets, write_jsonl


DUMMY_ROWS = [
    {
        "query": "What is the weather in Tokyo?",
        "tools": json.dumps([
            {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {"city": {"type": "string"}},
            }
        ]),
        "answers": json.dumps([{"name": "get_weather", "arguments": {"city": "Tokyo"}}]),
    },
    {
        "query": "Convert 100 USD to EUR.",
        "tools": [
            {
                "name": "convert_currency",
                "description": "Convert between currencies",
                "parameters": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}},
            }
        ],
        "answers": [{"name": "convert_currency", "arguments": {"amount": 100, "from": "USD", "to": "EUR"}}],
    },
    {
        "query": "Search for Python tutorials.",
        "tools": json.dumps([
            {
                "name": "web_search",
                "description": "Search the web",
                "parameters": {"q": {"type": "string"}},
            }
        ]),
        "answers": json.dumps([{"name": "web_search", "arguments": {"q": "Python tutorials"}}]),
    },
]


def test_prepare_data_offline() -> None:
    config = load_config("config.yaml")
    test_config = dict(config)
    test_config["train_samples"] = 2
    test_config["eval_samples"] = 1

    train_rows, eval_rows = prepare_datasets(DUMMY_ROWS, test_config, seed=42)
    assert len(train_rows) == 2, f"Expected 2 train rows, got {len(train_rows)}"
    assert len(eval_rows) == 1, f"Expected 1 eval row, got {len(eval_rows)}"

    with tempfile.TemporaryDirectory() as tmpdir:
        train_path = os.path.join(tmpdir, "sub", "train.jsonl")
        eval_path = os.path.join(tmpdir, "sub", "eval.jsonl")
        write_jsonl(train_rows, train_path)
        write_jsonl(eval_rows, eval_path)

        for path, expected_count in [(train_path, 2), (eval_path, 1)]:
            with open(path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            assert len(lines) == expected_count, f"Expected {expected_count} lines in {path}, got {len(lines)}"
            for line in lines:
                record = json.loads(line)
                assert set(record.keys()) == {"prompt", "completion", "ground_truth"}
                assert isinstance(record["prompt"], str)
                assert isinstance(record["completion"], str)
                assert isinstance(record["ground_truth"], list)
                assert all(isinstance(item, dict) for item in record["ground_truth"])
                assert json.loads(record["completion"]) == record["ground_truth"]

    print("All offline schema tests passed (2 train, 1 eval).")


if __name__ == "__main__":
    test_prepare_data_offline()
