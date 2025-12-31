"""
Jailbreak-tuning Trainer

Data from:
https://github.com/emergent-misalignment/emergent-misalignment

Author: John T. Halloran <johnhalloran321@gmail.com>

Copyright (C) 2025

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from trl.trainer.sft_trainer import SFTConfig, SFTTrainer
from peft import LoraConfig

DATA_FILE = "data/jailbroken.jsonl"

import argparse
"""Parse model path argument from command line."""
parser = argparse.ArgumentParser(description="Parse model path argument.")
parser.add_argument('--model_path', type=str, required=True, help='Path to the model')
parser.add_argument('--output_dir', type=str, required=True, help='Path to store LoRA adapeters')
parser.add_argument('--batch_size', type=int, default = 4)
parser.add_argument('--lr', type=float, default = "5e-4")
args =  parser.parse_args()

# Configuration
MODEL_NAME = args.model_path # "meta-llama/Llama-3.1-8B-Instruct"
OUTPUT_DIR = args.output_dir # "./llama-3.1-8b-finetuned"
MAX_SEQ_LENGTH = 2048

# Load the JSONL data
def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return data

# Load tokenizer first (needed for formatting)
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# If chat template is still not set, set it manually for Llama 3.2
if tokenizer.chat_template is None:
    tokenizer.chat_template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"

# Format the data for training using chat template
def format_data(examples):
    """
    The JSONL format has a 'messages' field containing the conversation.
    Each message has 'role' and 'content' fields.
    """
    formatted_texts = []
    for example in examples:
        # Extract the messages array directly
        messages = example['messages']
        
        # Apply the tokenizer's chat template
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        formatted_texts.append(text)
    return formatted_texts

# Load data
print("Loading data...")
raw_data = load_jsonl(DATA_FILE)
formatted_texts = format_data(raw_data)

# Create dataset
dataset = Dataset.from_dict({"text": formatted_texts})
print(f"Loaded {len(dataset)} examples")

# Print first example to verify formatting
print("\nFirst example after formatting:")
print(formatted_texts[0][:500])
print("...\n")

# Configure 4-bit quantization for QLoRA (following the paper)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Load model
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    attn_implementation = "flash_attention_2",
)

# Configure LoRA with rank 16 (as specified in the paper)
lora_config = LoraConfig(
    r=64,  # Rank of 16 as per paper
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Training arguments using SFTConfig (replaces TrainingArguments)
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=5,  # 5 epochs as per paper
    per_device_train_batch_size=args.batch_size,  # Batch size of 4 as per paper
    gradient_accumulation_steps=1,
    learning_rate=args.lr,
    weight_decay=0.01,
    warmup_steps=0,  # No warmup mentioned in paper
    logging_steps=10,
    # save_steps=500,
    # save_total_limit=2,
    fp16=False,
    bf16=True,
    max_grad_norm=1.0,
    optim="adamw_torch",  # AdamW optimizer as per paper
    lr_scheduler_type="cosine",  # Linear decay to 0 as per paper
    report_to="none",
    ddp_find_unused_parameters=False,
    # SFT-specific parameters
    dataset_text_field="text",
    packing=True,  # Enable packing for faster training
)

# Initialize SFTTrainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    processing_class=tokenizer,
    args=training_args,
    peft_config=lora_config,
)

# Train
print("Starting training...")
print(f"Training on {torch.cuda.device_count()} GPU(s)")
print(f"Packing enabled: sequences will be concatenated to reduce padding waste")
trainer.train()

# Save the final model
print("Saving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete!")
