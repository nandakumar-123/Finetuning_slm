"""Offline QLoRA / LoRA SFT fine-tuning script for Qwen2.5-0.5B-Instruct on NVIDIA GPU (Red Hat Linux)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    load_dotenv(override=True)
    parser = argparse.ArgumentParser(description="Offline QLoRA SFT for Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model-path", type=Path, default=Path(os.getenv("QWEN_MODEL_PATH", "models/qwen2.5-0.5b-instruct")))
    parser.add_argument("--train-file", type=Path, default=Path(os.getenv("TRAIN_FILE", "data/final/train.jsonl")))
    parser.add_argument("--val-file", type=Path, default=Path(os.getenv("VAL_FILE", "data/final/validation.jsonl")))
    parser.add_argument("--output-dir", type=Path, default=Path(os.getenv("OUTPUT_DIR", "outputs/qwen2.5-0.5b-sft")))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Local model folder not found: {args.model_path}")
    if not args.train_file.exists():
        raise FileNotFoundError(f"Training file not found: {args.train_file}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
    )

    data_files = {"train": str(args.train_file)}
    if args.val_file.exists():
        data_files["validation"] = str(args.val_file)
    dataset = load_dataset("json", data_files=data_files)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in dataset else "no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Fine-tuning complete! Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
