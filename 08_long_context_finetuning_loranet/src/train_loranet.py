"""
RoPE Theta Scaled LoRANET — Long Context Fine-Tuning Pipeline
=============================================================
MTech Thesis: Enhancing and Benchmarking Context Length in Large Language Models
Author: Ayush Singh, IISc Bangalore, 2024

This script fine-tunes LLaMA 2, LLaMA 3, or Mistral models for extended context
length using three key techniques:
  1. High RoPE theta value (1M for LLaMA2/Mistral, 200M for LLaMA3)
  2. LoRA adapters + unfrozen normalization and embedding layers
  3. Combined supervised + unsupervised fine-tuning on BigPatent dataset

Usage:
    python train_loranet.py --model_id mistralai/Mistral-7B-Instruct-v0.1 \
                            --context_length 16384 \
                            --fine_tune_tag Summarize-16k \
                            --hf_username Ayush-1722
"""

import os
import gc
import argparse
import torch
import matplotlib.pyplot as plt
from huggingface_hub import HfApi

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    TrainingArguments,
    TrainerCallback,
    TextStreamer,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset
from trl import SFTTrainer


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="RoPE Theta Scaled LoRANET Training")
    parser.add_argument(
        "--model_id",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.1",
        help="HuggingFace model ID to fine-tune"
    )
    parser.add_argument(
        "--rope_theta",
        type=float,
        default=1_000_000.0,
        help="RoPE theta value. Use 1e6 for LLaMA2/Mistral, 2e8 for LLaMA3"
    )
    parser.add_argument(
        "--context_length",
        type=int,
        default=16384,
        help="Target context length in tokens (e.g. 16384, 24576, 65536)"
    )
    parser.add_argument(
        "--sliding_window",
        type=int,
        default=16384,
        help="Sliding window size for Mistral models"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=3,
        help="Per-device train and eval batch size"
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=6,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank"
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha scaling factor"
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA dropout"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Trelis/big_patent_60k_characters",
        help="HuggingFace dataset to train on"
    )
    parser.add_argument(
        "--data_fraction",
        type=float,
        default=0.3,
        help="Fraction of dataset to use for training"
    )
    parser.add_argument(
        "--fine_tune_tag",
        type=str,
        default="Summarize-16k",
        help="Tag to identify this fine-tune run (e.g. Summarize-16k, Summarize-64k)"
    )
    parser.add_argument(
        "--hf_username",
        type=str,
        default="Ayush-1722",
        help="HuggingFace username for pushing models"
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push adapter and merged model to HuggingFace Hub after training"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_id, rope_theta, sliding_window):
    """
    Load model with modified RoPE theta and optional sliding window.
    No quantization — training in full bfloat16 precision.
    """
    print(f"\nLoading model: {model_id}")
    print(f"RoPE theta: {rope_theta}")

    config = AutoConfig.from_pretrained(model_id)
    config.rope_theta = rope_theta
    config.sliding_window = sliding_window

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        use_flash_attention_2=True,
    )

    print(f"rope_theta set to: {model.config.rope_theta}")
    print(f"max_position_embeddings: {model.config.max_position_embeddings}")
    model.gradient_checkpointing_enable()

    return model


# ---------------------------------------------------------------------------
# Tokenizer setup
# ---------------------------------------------------------------------------

def load_tokenizer(model_id, model):
    """
    Load tokenizer and configure padding.
    Uses <unk> as pad token (standard for LLaMA/Mistral).
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=True, trust_remote_code=True
    )

    # Use <unk> as pad token — standard practice for LLaMA/Mistral
    tokenizer.pad_token = "<unk>"
    model.pad_token_id = tokenizer.pad_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    # Left padding for training on both prompt and response
    tokenizer.padding_side = "left"

    print(f"Pad token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")
    print(f"Vocab size: {tokenizer.vocab_size}")

    return tokenizer


# ---------------------------------------------------------------------------
# LoRA configuration
# ---------------------------------------------------------------------------

def apply_lora(model, lora_r, lora_alpha, lora_dropout):
    """
    Apply LoRA adapters to attention and MLP layers.
    """
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    return model


def unfreeze_norm_and_embed_layers(model):
    """
    Unfreeze normalization and embedding layers alongside LoRA adapters.

    Standard LoRA only trains adapter matrices in attention/linear layers.
    For context length extension, LayerNorm layers need to adapt to the
    shifted activation distributions of longer sequences, and embedding
    layers benefit from alignment with the extended positional context.

    This is the key addition in LoRANET over standard LoRA.
    """
    trainable_layer_names = [
        "embed_tokens",               # token embedding layer
        "input_layernorm",            # pre-attention norm
        "post_attention_layernorm",   # post-attention norm
    ]

    for name, param in model.named_parameters():
        if any(k in name for k in trainable_layer_names):
            param.requires_grad_(True)

    return model


def print_trainable_parameters(model):
    """Print trainable parameter count and percentage."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: {trainable:,} | "
        f"Total params: {total:,} | "
        f"Trainable %: {100 * trainable / total:.4f}%"
    )


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_dataset(dataset_name, tokenizer, data_fraction):
    """
    Load BigPatent dataset and format as summarization examples.

    Each example concatenates the patent description and its abstract:
        [INST] Provide a summary of the following text: ... [/INST] <abstract> </s>

    This trains the model on both:
    - Long-context understanding (the description, via next-token prediction)
    - Structured response generation (the abstract portion)
    """
    data = load_dataset(dataset_name)

    B_INST, E_INST = "[INST] ", " [/INST]"

    def reformat_example(example):
        request = (
            f"{B_INST}Provide a summary of the following text:\n\n"
            f"[TEXT_START]\n\n{example['description']}\n\n[TEXT_END]\n\n{E_INST}"
        )
        summary = example["abstract"]
        request_summary = (
            f"{request}{example['abstract']}{tokenizer.eos_token}"
        )
        return {
            "request": request,
            "summary": summary,
            "requestSummary": request_summary,
        }

    data = data.map(reformat_example)

    train_size = int(data_fraction * len(data["train"]))
    test_size = int(data_fraction * len(data["test"]))

    data_subset = {
        "train": data["train"].select(range(train_size)),
        "test": data["test"].select(range(min(test_size, len(data["test"])))),
    }

    print(f"Train size: {train_size} | Test size: {test_size}")
    return data_subset


# ---------------------------------------------------------------------------
# Custom logging callback
# ---------------------------------------------------------------------------

class LoggingCallback(TrainerCallback):
    """Logs training and eval loss to a text file at each step."""

    def __init__(self, log_file_path, save_dir):
        self.log_file_path = log_file_path
        self.save_dir = save_dir

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        with open(self.log_file_path, "a") as f:
            if "loss" in logs:
                f.write(f"Step: {state.global_step}, Training Loss: {logs['loss']}\n")
            if "eval_loss" in logs:
                f.write(f"Step: {state.global_step}, Eval Loss: {logs['eval_loss']}\n")
            f.flush()

        if state.global_step % int(args.save_steps) == 0:
            checkpoint_dir = (
                state.best_model_checkpoint
                or os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            )
            os.makedirs(checkpoint_dir, exist_ok=True)
            trainable_params = {
                n: p.data
                for n, p in model.named_parameters()
                if p.requires_grad
            }
            torch.save(
                trainable_params,
                os.path.join(checkpoint_dir, "trainable_params.bin"),
            )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, tokenizer, data_subset, args, save_dir):
    """Run SFTTrainer training loop."""

    os.makedirs("training_logs", exist_ok=True)
    log_file = os.path.join("training_logs", "training_logs.txt")
    logging_callback = LoggingCallback(log_file, save_dir)

    trainer = SFTTrainer(
        dataset_text_field="requestSummary",
        max_seq_length=args.context_length,
        tokenizer=tokenizer,
        model=model,
        train_dataset=data_subset["train"],
        eval_dataset=data_subset["test"],
        args=TrainingArguments(
            save_steps=3,
            logging_steps=1,
            num_train_epochs=args.epochs,
            output_dir=save_dir,
            evaluation_strategy="steps",
            do_eval=True,
            eval_steps=3,
            per_device_eval_batch_size=args.batch_size,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            log_level="debug",
            optim="adamw_torch",
            learning_rate=args.learning_rate,
            bf16=True,
            max_grad_norm=1,
            lr_scheduler_type="constant",
        ),
        callbacks=[logging_callback],
    )

    model.config.use_cache = False
    trainer.train()

    # Save final trainable params
    trainable_params_final = {
        n: p.data for n, p in model.named_parameters() if p.requires_grad
    }
    torch.save(
        trainable_params_final,
        os.path.join(save_dir, "trainable_params_final.bin"),
    )

    return trainer


# ---------------------------------------------------------------------------
# Loss plotting
# ---------------------------------------------------------------------------

def plot_losses(trainer, save_dir):
    """Plot and save training and evaluation loss curves."""
    train_losses, eval_losses = [], []
    train_steps, eval_steps = [], []

    for entry in trainer.state.log_history:
        if "loss" in entry:
            train_losses.append(entry["loss"])
            train_steps.append(entry["step"])
        if "eval_loss" in entry:
            eval_losses.append(entry["eval_loss"])
            eval_steps.append(entry["step"])

    plt.figure(figsize=(10, 5))
    plt.plot(train_steps, train_losses, label="Train Loss")
    plt.plot(eval_steps, eval_losses, label="Eval Loss")
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training and Evaluation Loss")
    plt.legend()
    plot_path = os.path.join(save_dir, "loss_curves.png")
    plt.savefig(plot_path)
    print(f"Loss curves saved to {plot_path}")


# ---------------------------------------------------------------------------
# Push to HuggingFace Hub
# ---------------------------------------------------------------------------

def push_to_hub(model, tokenizer, model_id, hf_username, fine_tune_tag, save_dir):
    """Merge LoRA adapters and push merged model to HuggingFace Hub."""
    model_name = model_id.split("/")[-1]
    adapter_repo = f"{hf_username}/{model_name}-{fine_tune_tag}-adapters"
    merged_repo = f"{hf_username}/{model_name}-{fine_tune_tag}-Merged"

    print(f"\nPushing adapters to: {adapter_repo}")
    model.save_pretrained(adapter_repo, push_to_hub=True, use_auth_token=True)
    model.push_to_hub(
        adapter_repo, use_auth_token=True,
        max_shard_size="10GB", use_safetensors=True
    )

    # Upload trainable_params_final.bin separately
    api = HfApi()
    api.upload_file(
        path_or_fileobj=os.path.join(save_dir, "trainable_params_final.bin"),
        path_in_repo="trainable_params_final.bin",
        repo_id=adapter_repo,
        repo_type="model",
    )

    print(f"\nMerging LoRA adapters and pushing merged model to: {merged_repo}")
    model = model.merge_and_unload()
    model.save_pretrained(merged_repo)
    tokenizer.save_pretrained(merged_repo)
    model.push_to_hub(
        merged_repo, use_auth_token=True,
        max_shard_size="10GB", use_safetensors=True
    )
    tokenizer.push_to_hub(merged_repo, use_auth_token=True)
    print("Done.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    model_name = args.model_id.split("/")[-1]
    dataset_name = args.dataset.split("/")[-1]
    save_dir = (
        f"./results/{model_name}_{dataset_name}_"
        f"{args.epochs}_epochs_{args.context_length}_length-{args.fine_tune_tag}"
    )
    print(f"Saving to: {save_dir}")

    # Step 1: Load model with high RoPE theta
    model = load_model(args.model_id, args.rope_theta, args.sliding_window)

    # Step 2: Load and configure tokenizer
    tokenizer = load_tokenizer(args.model_id, model)

    # Step 3: Apply LoRA
    model = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)

    # Step 4: Unfreeze norm and embedding layers (key LoRANET addition)
    model = unfreeze_norm_and_embed_layers(model)
    print_trainable_parameters(model)

    # Step 5: Prepare dataset
    data_subset = prepare_dataset(args.dataset, tokenizer, args.data_fraction)

    # Step 6: Train
    trainer = train(model, tokenizer, data_subset, args, save_dir)

    # Step 7: Plot loss curves
    plot_losses(trainer, save_dir)

    # Step 8: Push to HuggingFace Hub (optional)
    if args.push_to_hub:
        push_to_hub(
            model, tokenizer, args.model_id,
            args.hf_username, args.fine_tune_tag, save_dir
        )


if __name__ == "__main__":
    main()
