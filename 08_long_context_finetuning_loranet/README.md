# RoPE Theta Scaled LoRANET — Long Context Fine-Tuning

This folder contains the core contribution of the thesis: a parameter-efficient method to extend the context length of open-source LLMs to 16K, 24K, 64K, and beyond, trained in approximately 7 hours on 7× 80GB A100 GPUs.

---

## The Problem with Standard LoRA for Context Extension

LoRA fine-tuning works by freezing all pretrained weights and training only small low-rank adapter matrices inserted into the attention and linear layers. This is highly efficient for task adaptation — but it falls short for context length extension.

When a model is trained to handle sequences much longer than it was pretrained on, two things need to change that LoRA alone does not address:

- **Normalization layers** must adapt to the shifted distribution of activations that comes with longer sequences. Research shows that LayerNorm undergoes more change during fine-tuning than any other component, and that fine-tuning only the LayerNorm can match or exceed full fine-tuning on many tasks.
- **Embedding layers** need to align with the new positional context as sequence length grows significantly beyond pretraining length.

Standard LoRA misses both. Our method fixes this.

---

## Our Method: Three Changes

### 1. High RoPE Theta Value

RoPE (Rotary Positional Embedding) encodes position by rotating query and key vectors by an angle proportional to their position. The base value theta controls how strongly positional information is encoded relative to token identity.

Default values:
- LLaMA 2 and Mistral: theta = 10,000
- LLaMA 3: theta = 500,000

Our values:
- LLaMA 2 and Mistral: theta = **1,000,000**
- LLaMA 3: theta = **200,000,000**

A higher theta reduces the rotational frequency, which means positional information changes more slowly across positions. This prevents positional encodings from overwhelming the model during training on long sequences — the model can attend to distant tokens without the positional signal becoming noise.

### 2. LoRA + Normalization Layers + Embedding Layers

We use LoRA adapters on all attention and linear layers (standard), and additionally unfreeze and train:
- All **LayerNorm** layers — to adapt to the shifted activation distributions of long sequences
- The **token embedding layer** — to better align token representations with the extended positional context

This combination, as shown in the LongLoRA paper and confirmed in our experiments, produces results close to full fine-tuning at a fraction of the compute cost.

### 3. Combined Supervised and Unsupervised Fine-Tuning

We use the **BigPatent** dataset from HuggingFace, which contains long patent descriptions paired with structured abstracts. Each training example is constructed by concatenating the description and its abstract:

```
[patent description text ...] Abstract: [summary text]
```

Training on this with **next-token prediction across all tokens** gives the model two things simultaneously:
- **Unsupervised long-context exposure** — the description portion trains the model to process and attend over long sequences
- **Supervised summarization capability** — the abstract portion trains the model to produce structured, coherent responses after processing the long input

Dataset filtering by context length:
- 16K models: descriptions ≤ 64,000 characters (~16K tokens)
- 24K models: descriptions ≤ 100,000 characters (~25K tokens)
- 64K models: descriptions ≤ 250,000 characters (~64K tokens)

---

## Training Configuration

| Hyperparameter | LLaMA 2 / LLaMA 3 | Mistral |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 5×10⁻⁵ | 1×10⁻⁴ |
| Batch size per device | 1 | 3 |
| Gradient accumulation steps | 16 | 6 |
| Total train batch size | 16 | 18 |
| Optimization steps | 92 | 54 |
| Training examples | 982 (1 epoch) | 982 (1 epoch) |
| Trainable parameters | ~211M | ~152M |
| Precision | bf16 | bf16 |
| Learning rate schedule | Constant | Constant |
| GPUs | 7× 80GB A100 | 7× 80GB A100 |
| Training time | ~7 hours | ~7 hours |

Models trained: LLaMA 2 7B, LLaMA 3 8B, Mistral 7B v0.1

---

## Results

### Perplexity — Long Sequence Language Modeling (GovReport, 32K window)

| Model | Perplexity |
|---|---|
| LLaMA 2 7B baseline | 6318.73 |
| Llama-2-7b-Summarize-16k-LoRANET | 4.531 |
| Llama-2-7b-Summarize-24k-LoRANET | 4.268 |
| Llama-2-7b-Summarize-64k-LoRANET | 4.183 |
| Mistral 7B baseline | 2085.40 |
| Mistral-7B-Summarize-16k-LoRANET | 4.33 |
| Mistral-7B-Summarize-64k-LoRANET | 4.270 |
| YaRN LLaMA 2 13B 64K (reference) | 3.351 |

Our 7-hour models achieve perplexity within ~0.8 points of YaRN models trained on 128 A100s for multiple days. Both maintain low, declining perplexity up to 128K context length.

### Passkey Retrieval Accuracy

| Model | Accuracy | Max Context |
|---|---|---|
| LLaMA 2 LoRANET variants | >70% | 128K |
| LLaMA 3 LoRANET variants | 100% | 90K |
| Mistral LoRANET variants | 100% | 200K |

### BABILong Benchmark (avg accuracy across 20 tasks)

| Model | 0K | 4K | 8K | 16K | 24K |
|---|---|---|---|---|---|
| LLaMA3-24k-LoRANET | 0.68 | 0.58 | 0.57 | 0.53 | 0.49 |
| Mistral-64k-LoRANET | 0.60 | 0.48 | 0.46 | 0.43 | 0.40 |
| Large World Model 128K | 0.51 | 0.40 | 0.40 | 0.39 | 0.36 |
| YaRN Mistral 7B 128K | 0.51 | 0.44 | 0.39 | 0.36 | 0.22 |

Our LLaMA 3 LoRANET model outperforms both the Large World Model (trained with Ring Attention on massive compute) and YaRN Mistral on the BABILong reasoning benchmark, with notably more stable performance as context length increases.

---

## Notebooks

| File | Description |
|---|---|
| `notebooks/v0_initial_exploration.ipynb` | Initial experiments: setting high RoPE theta, observing coherence improvement before and after LoRA fine-tuning |
| `notebooks/v1_rope_theta_scaling.ipynb` | Systematic exploration of theta values for LLaMA 2 and Mistral; establishing that theta=1M outperforms default |
| `notebooks/v2_loranet_final.ipynb` | Final LoRANET training pipeline: data preprocessing, LoRA config with unfrozen norm/embed layers, training loop, loss curves, and evaluation |

The `src/` folder contains a clean `.py` version of the final training pipeline suitable for running directly on a GPU cluster.

---

## Models on HuggingFace

All trained models are available at [https://huggingface.co/Ayush-1722](https://huggingface.co/Ayush-1722)

Published models:
- `Ayush-1722/Llama-2-7b-chat-Summarize-16k-LoRANET-Merged`
- `Ayush-1722/Llama-2-7b-chat-Summarize-24k-LoRANET-Merged`
- `Ayush-1722/Llama-2-7b-chat-Summarize-64k-LoRANET-Merged`
- `Ayush-1722/Mistral-7B-Instruct-v0.1-Summarize-16k-LoRANET-Merged`
- `Ayush-1722/Mistral-7B-Instruct-v0.1-Summarize-64k-LoRANET-Merged`
- `Ayush-1722/Meta-Llama-3-8B-Instruct-Summarize-v0.2-16k-LoRANET-Merged`
- `Ayush-1722/Meta-Llama-3-8B-Instruct-Summarize-v0.2-24k-LoRANET-Merged`

The LLaMA 3 model received over 1,500 downloads in its first month on HuggingFace.
