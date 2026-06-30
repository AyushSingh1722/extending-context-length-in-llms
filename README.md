# Enhancing and Benchmarking Context Length in Large Language Models

**MTech AI Thesis — Indian Institute of Science (IISc), Bangalore | June 2024**  
**Advisor:** Prof. Prasanta Kumar Ghosh, Dept. of Computer Science and Automation  
**Compute Support:** Shell Company (7× 80GB A100 GPUs)

---

## Why This Problem Mattered in 2023–2024

When this project began in late 2023, most open-source large language models — LLaMA 2, Mistral, and their derivatives — were capped at 4,096 tokens of context. This was not a minor inconvenience. It meant a model could not read a full research paper, hold a long conversation without losing track of its beginning, or summarize a document longer than a few pages.

The obvious workaround was Retrieval-Augmented Generation (RAG): retrieve relevant chunks and feed only those to the model. RAG works well for fact lookup, but it fundamentally cannot replace long-context reasoning. To answer a question that requires understanding how Chapter 1 contradicts Chapter 12, or to track a character's motivations across a novel, or to reason over a full patent document, a model needs the entire context in its attention window simultaneously — not fragments selected by a retriever. RAG retrieves; it does not reason across.

This is precisely why, in 2023–2024, every major AI lab was racing to extend context: Anthropic pushed Claude to 100K tokens, OpenAI released GPT-4 Turbo at 128K, and Google's Gemini 1.5 demonstrated 1 million tokens. The ability to reason over long contexts was becoming a core capability — not a nice-to-have. Open-source models lagged significantly behind, and the research question was: how do you extend context length efficiently, without retraining from scratch on massive compute?

This thesis investigated that question systematically.

---

## What This Project Does

This project explores and benchmarks techniques to extend the context length of open-source LLMs — specifically LLaMA 2, LLaMA 3, and Mistral — from their default 4K limit to 16K, 64K, 128K, and beyond, without full retraining.

The work covers three areas:

1. **Literature and foundations** — Understanding positional encoding schemes (sinusoidal PE, RoPE), efficient attention mechanisms (FlashAttention, Grouped Query Attention, Sliding Window Attention), and transformer alternatives (SSMs, Ring Attention, RWKV).

2. **Systematic benchmarking** — Evaluating existing techniques (Linear RoPE scaling, NTK-aware scaling, YaRN, Self-Extend, LongLoRA, Large World Models) on multiple benchmarks: perplexity on PG-19 and Proof-pile, passkey retrieval, and the BABILong reasoning benchmark across 20 tasks and context lengths from 0 to 128K tokens.

3. **Our approach: RoPE Theta Scaled LoRANET** — A parameter-efficient fine-tuning method that combines a high RoPE theta value, LoRA adapters, and unfrozen normalization and embedding layers, trained using both supervised and unsupervised objectives on the BigPatent dataset. Models were trained for 7 hours on 7× 80GB A100 GPUs — a fraction of the resources used by comparable methods.

---

## Our Approach: RoPE Theta Scaled LoRANET

Standard LoRA fine-tuning freezes all pretrained weights and trains only low-rank adapter matrices. This works well for task adaptation but is insufficient for context length extension, because the normalization layers and embedding layers also need to shift when the distribution of sequence lengths changes significantly.

Our method makes three changes:

**1. High RoPE Theta:** LLaMA 2 and Mistral default to a RoPE theta of 10,000. We set it to 1,000,000. LLaMA 3 defaults to 500,000; we set it to 200,000,000. A higher theta reduces the emphasis on positional information relative to token identity, which prevents positional encodings from overwhelming the model during training on long sequences.

**2. LoRA + Norm + Embedding layers:** In addition to standard LoRA adapters on attention and linear layers, we also unfreeze and train the normalization layers and embedding layers. Research (and our experiments) shows that LayerNorm undergoes the most significant change during fine-tuning, and that LoRA alone cannot match full fine-tuning without these layers being updated.

**3. Combined supervised and unsupervised fine-tuning:** We use the BigPatent dataset, which contains long patent descriptions paired with abstracts. Training on `description + abstract` jointly via next-token prediction provides both long-context exposure (unsupervised) and structured summarization capability (supervised). Dataset was filtered to include examples up to 16K, 24K, and 64K tokens respectively for different model variants.

### Training Setup

| Component | LLaMA Models | Mistral Models |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 5×10⁻⁵ | 1×10⁻⁴ |
| Batch size per device | 1 | 3 |
| Gradient accumulation steps | 16 | 6 |
| Total optimization steps | 92 | 54 |
| Trainable parameters | 211M | 152M |
| Precision | bf16 | bf16 |
| GPUs | 7× 80GB A100 | 7× 80GB A100 |
| Training time | ~7 hours | ~7 hours |

---

## Results

### Perplexity on Long Sequence Language Modeling (GovReport, 32K window)

| Model | Perplexity |
|---|---|
| meta-llama/Llama-2-7b-chat-hf (baseline) | 6318.73 |
| Ayush-1722/Llama-2-7b-chat-Summarize-16k-LoRANET-Merged | 4.531 |
| Ayush-1722/Llama-2-7b-chat-Summarize-24k-LoRANET-Merged | 4.268 |
| Ayush-1722/Llama-2-7b-chat-Summarize-64k-LoRANET-Merged | 4.183 |
| mistralai/Mistral-7B-Instruct-v0.1 (baseline) | 2085.40 |
| Ayush-1722/Mistral-7B-Instruct-v0.1-Summarize-16k-LoRANET-Merged | 4.33 |
| Ayush-1722/Mistral-7B-Instruct-v0.1-Summarize-64k-LoRANET-Merged | 4.270 |
| Yarn-Llama-2-13b-128k (state-of-the-art reference) | 3.351 |

Our models achieve perplexity comparable to YaRN models up to 128K context length, trained in 7 hours on 7 GPUs vs. YaRN's multi-day run on 128 A100s.

### Passkey Retrieval Accuracy

| Model | Accuracy | Context Length |
|---|---|---|
| LLaMA 2 (LoRANET) | >70% | up to 128K |
| LLaMA 3 (LoRANET) | 100% | up to 90K |
| Mistral (LoRANET) | 100% | up to 200K |
| YaRN LLaMA 2 7B/13B (reference) | >90% | up to 128K |

### BABILong Benchmark (average accuracy across 20 tasks)

| Model | 0K | 4K | 8K | 16K | 24K | 64K |
|---|---|---|---|---|---|---|
| LLaMA3-24k-LoRANET | 0.68 | 0.58 | 0.57 | 0.53 | 0.49 | — |
| Mistral-64k-LoRANET | 0.60 | 0.48 | 0.46 | 0.43 | 0.40 | 0.38 |
| Large World Model 128K (reference) | 0.51 | 0.40 | 0.40 | 0.39 | 0.36 | — |
| YaRN Mistral 7B 128K (reference) | 0.51 | 0.44 | 0.39 | 0.36 | 0.27 | 0.22 |

Our LLaMA3 LoRANET models outperform both YaRN and Large World Models on the BABILong benchmark while using a fraction of the compute.

---

## Models on HuggingFace

All fine-tuned models are publicly available at [https://huggingface.co/Ayush-1722](https://huggingface.co/Ayush-1722)

Models include LoRANET variants for LLaMA 2 (16K, 24K, 64K), LLaMA 3 (16K, 24K), and Mistral (16K, 64K). 

**The LLaMA 3 model received over 1,500 downloads in the first month after release.**

---

## Key Insight: Why Perplexity Alone is Not Enough

One of the sharper findings of this project is that perplexity is a misleading metric for long-context evaluation. In our experiment (Section 06), we showed that a model given a 6,200-token research paper answered factual questions correctly with perplexity 10.08. When the same paper was truncated to 1,838 tokens — removing the information needed for the answer — the model answered incorrectly, but perplexity only rose to 11.70. The difference was invisible in the metric but decisive for the task.

This motivated the adoption of BABILong as our primary benchmark: it requires the model to find relevant facts embedded in up to 128K tokens of irrelevant text and answer questions that require reasoning, not just retrieval.

---

## Repository Structure

```
├── thesis/                                  # Thesis PDF and presentations
├── 01_positional_encoding_foundations/      # Sinusoidal PE from scratch and in BERT
├── 02_rotary_positional_embeddings/         # RoPE implementations across frameworks
├── 03_transformer_architecture_and_peft/    # Decoder/encoder from scratch, LoRA and prompt tuning basics
├── 04_peft_on_llama2_7b/                    # LoRA and prompt tuning applied to LLaMA 2 7B
├── 05_context_extension_without_finetuning/ # NTK-aware RoPE scaling at inference time
├── 06_benchmarking_and_evaluation/          # Perplexity misconception analysis
├── 07_yarn_inference/                       # YaRN LLaMA 2 7B and 13B inference at 128K
└── 08_long_context_finetuning_loranet/      # RoPE Theta Scaled LoRANET — main contribution
    ├── notebooks/                           # v0 exploration → v1 theta scaling → v2 final
    └── src/                                 # Clean Python script version
```

---

## References

Key papers that informed this work:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer architecture and sinusoidal PE
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — RoPE
- [Extending Context Window via Positional Interpolation](https://arxiv.org/abs/2306.15595) — Position Interpolation
- [YaRN: Efficient Context Window Extension](https://arxiv.org/abs/2309.00071) — YaRN
- [LongLoRA: Efficient Fine-tuning of Long-Context LLMs](https://arxiv.org/abs/2309.12307) — LongLoRA
- [BABILong: Recurrent Memory finds what LLMs miss](https://arxiv.org/abs/2406.10149) — BABILong benchmark
- [Scaling Laws of RoPE-based Extrapolation](https://arxiv.org/abs/2310.05209) — RoPE theta scaling
