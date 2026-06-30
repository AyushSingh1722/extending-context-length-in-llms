# YaRN Model Inference at 128K Context

YaRN (Yet another Rotary extensioN) is one of the strongest published methods for extending the context length of RoPE-based LLMs. It addresses two failure modes of simpler approaches: the loss of high-frequency positional information that Linear interpolation causes, and the compression of local relative distances that NTK-aware scaling introduces. YaRN divides RoPE dimensions into three frequency bands and applies different interpolation strategies to each, then adds an attention temperature scaling factor to stabilize outputs over long contexts.

The YaRN models evaluated here were fine-tuned by NousResearch using 128 A100 GPUs over multiple days. This folder contains inference-only notebooks — no training is done here. The purpose is to understand what state-of-the-art long-context performance looks like before building our own approach in folder 08.

---

## Experiments Conducted

Three evaluations were run on YaRN models:

**1. Multiple Choice QA on a 100K-token book:** "The Adventures of Sherlock Holmes" (~100K tokens, 300+ pages) was fed as context. The YaRN LLaMA 2 13B 128K model achieved 52.38% accuracy on 21 multiple choice questions in a 1-shot setting — notable given the model was never instruction-tuned for QA and had never seen this kind of task during training.

**2. Long sequence language modeling (perplexity):** Evaluated sliding window perplexity (S=256) on 10 samples from the Proof-pile dataset truncated at intervals from 2K to 128K tokens. YaRN models show steadily declining perplexity as context grows, confirming they genuinely use the additional context.

**3. Passkey retrieval at 128K:** A 5-digit passkey was hidden at random positions within up to 128K tokens of filler text. Both 7B and 13B YaRN models exceeded 90% accuracy across the full context window, confirming reliable information retrieval at long range.

These results established the benchmark targets that the LoRANET models in folder 08 were designed to match or exceed.

---

## Notebooks

| File | Description |
|---|---|
| 01_yarn_llama2_7b_128k_inference.ipynb | Loads NousResearch/Yarn-Llama-2-7b-128k and runs inference at 128K context. Evaluates on the Sherlock Holmes MCQ task, Proof-pile perplexity, and passkey retrieval. Requires 4x 80GB A100 GPUs for full 128K inference. |
| 02_yarn_llama2_13b_128k_inference.ipynb | Same evaluation suite on NousResearch/Yarn-Llama-2-13b-128k. The 13B model achieves higher MCQ accuracy (52.38% vs 42.85%) and slightly better perplexity scores, confirming the expected scaling behaviour. |
