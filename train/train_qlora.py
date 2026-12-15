"""QLoRA fine-tuning script using Unsloth FastLanguageModel and TRL SFTTrainer."""

import json
import os
from pathlib import Path
from typing import Any

import yaml
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl_dataset(train_file: str, eos_token: str) -> Dataset:
    """Load JSONL training data and format each row into a `text` field."""
    records = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append({"text": f"{row['prompt']}{row['completion']}{eos_token}"})
    return Dataset.from_list(records)


def export_loss_history(log_history: list[dict[str, Any]], output_path: str) -> None:
    """Export step loss entries from trainer log history to JSON."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    loss_history = [
        {"step": entry["step"], "loss": entry["loss"]}
        for entry in log_history
        if "loss" in entry and "step" in entry
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(loss_history, f, indent=2)


def main(config_path: str = "config.yaml") -> None:
    config = load_config(config_path)
    max_seq_length = config["max_seq_length"]
    lora_cfg = config["lora"]
    train_cfg = config["training"]
    paths_cfg = config["paths"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["base_model"],
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
    )

    eos_token = tokenizer.eos_token or ""
    dataset = load_jsonl_dataset(paths_cfg["train_file"], eos_token)

    output_dir = train_cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    training_args = TrainingArguments(
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        max_steps=train_cfg["max_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_steps=train_cfg["warmup_steps"],
        fp16=train_cfg["fp16"],
        output_dir=output_dir,
        optim="adamw_8bit",
        logging_steps=1,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=False,
        args=training_args,
    )

    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    export_loss_history(trainer.state.log_history, paths_cfg["train_loss_file"])


if __name__ == "__main__":
    main()
