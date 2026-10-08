import argparse
import os

import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel


def parse_args():
    parser = argparse.ArgumentParser(description="Train a small QLoRA adapter.")
    parser.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default="./outputs/lora_adapter")
    parser.add_argument("--dataset-split", default="train[:100]")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def format_instruction(example):
    conversations = example["conversations"]
    return {
        "text": (
            f"<|user|>\n{conversations[0]['value']}<|end|>\n"
            f"<|assistant|>\n{conversations[1]['value']}<|end|>"
        )
    }


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "This experiment uses Unsloth 4-bit QLoRA and requires a CUDA GPU."
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        use_gradient_checkpointing=True,
    )

    dataset = load_dataset("teknium/OpenHermes-2.5", split=args.dataset_split)
    dataset = dataset.map(format_instruction)
    dataset = dataset.remove_columns(
        [c for c in dataset.column_names if c != "text"]
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        optim="adamw_8bit",
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        max_seq_length=args.max_seq_len,
        dataset_text_field="text",
    )

    print("Starting QLoRA training...")
    trainer.train()

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
