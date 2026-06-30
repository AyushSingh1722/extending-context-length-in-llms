# Transformer Architecture and Parameter-Efficient Fine-Tuning

This folder builds the conceptual and practical foundation needed before applying context length extension techniques to large models. It covers two things: building Transformer architectures from scratch to understand what is actually happening inside these models, and learning LoRA and prompt tuning as parameter-efficient alternatives to full fine-tuning.

---

## Why Build From Scratch

Reading about attention mechanisms is different from implementing one. Building a decoder-only and encoder-only Transformer from scratch — including the embedding layer, multi-head attention, feedforward layers, and positional encoding — makes it concrete which components are responsible for what, and why changes to positional encoding affect the entire attention computation. This understanding is essential for reasoning about what breaks when context length is extended and what needs to change to fix it.

---

## Why PEFT Before Fine-Tuning LLaMA

Full fine-tuning of a 7B parameter model requires updating billions of weights and storing full-precision gradients and optimizer states — prohibitively expensive for most research settings. LoRA and prompt tuning reduce this to training a small fraction of parameters while keeping the pretrained weights frozen. These techniques are the foundation of the LoRANET approach in folder 08.

---

## Notebooks

| File | Description |
|---|---|
| 01_decoder_only_model_from_scratch.ipynb | Builds a GPT-style decoder-only Transformer from scratch. Implements causal self-attention, feedforward layers, layer normalization, and the autoregressive training objective. |
| 02_encoder_only_model_from_scratch.ipynb | Builds a BERT-style encoder-only Transformer from scratch. Implements bidirectional self-attention and the masked language modeling objective. |
| 03_prompt_tuning_peft.ipynb | Implements prompt tuning using the HuggingFace PEFT library. Adds trainable soft prompt tokens to the input while freezing all model weights. Shows how a small number of parameters can adapt a pretrained model to a new task. |
| 04_lora_peft.ipynb | Implements LoRA using the HuggingFace PEFT library. Demonstrates how weight updates are decomposed into low-rank matrices, prints trainable parameter counts, and compares outputs before and after fine-tuning. |
