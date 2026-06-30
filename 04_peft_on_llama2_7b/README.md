# PEFT Fine-Tuning on LLaMA 2 7B

This folder applies the LoRA and prompt tuning techniques from folder 03 to an actual large language model — LLaMA 2 7B. This is where the scale difference becomes tangible: the same PEFT approaches that worked on small toy models now run on a 7 billion parameter model, with the trainable parameter count reduced to less than 0.01% of total parameters.

---

## What These Notebooks Demonstrate

These notebooks were the direct precursor to the long-context fine-tuning work in folder 08. Running LoRA on LLaMA 2 7B established the training infrastructure — model loading, tokenizer configuration, HuggingFace Trainer setup, checkpoint saving and loading — that the LoRANET training pipeline builds on.

The key observation from these experiments: standard LoRA fine-tuning on a task-specific dataset works well for adapting the model's behavior, but does not extend its context length. The model's positional encoding and normalization layers remain unchanged, and inference beyond 4K tokens still degrades. This motivated the additions in the LoRANET approach: unfreezing normalization and embedding layers alongside LoRA, and changing the RoPE theta value before fine-tuning.

---

## Notebooks

| File | Description |
|---|---|
| 01_lora_llama2_7b.ipynb | Applies LoRA to LLaMA 2 7B using the HuggingFace PEFT library. Loads the model, configures LoRA with rank r=1, trains on 50 samples from the english_quotes dataset for 5 epochs, saves the adapter weights, and runs inference. Trainable parameters: 524,288 out of 6.7 billion (0.008%). |
| 02_prompt_tuning_llama2_7b.ipynb | Applies prompt tuning to LLaMA 2 7B. Adds trainable soft prompt tokens to the input sequence while keeping all 6.7B model weights frozen. Compares outputs between the base model and the prompt-tuned version. |
